package okay.llm

import okay.effects.json.Json

/** OPENAI'S RESPONSES API (`/v1/responses`; codex speaks only it): a request as the chat request it means, so it is
 * the same `Ask` as `/v1/chat/completions` (and whatever the backend adds to one, abilities included); a turn as the
 * response's output items, whole or as its events */
object Responses:
  private def s(x: String): Json = Json.Str(x)
  private def n(x: Long): Json = Json.num(x)

  private def textOf(content: Json): String = content match
    case Json.Str(t) => t
    case Json.Arr(parts) => parts.flatMap(p => p.field("text").map(_.string)).mkString("\n")
    case _ => ""

  /** a `custom` tool (codex's freeform `apply_patch`) is offered as a function of one string argument, `input` */
  private val customParams = Json.obj("type" -> s("object"), "properties" -> Json.obj("input" ->
    Json.obj("type" -> s("string"), "description" -> s("the tool's input, as its description says"))),
    "required" -> Json.arr(s("input")))

  /** the names of the request's `custom` tools: their calls go back as `custom_tool_call` items */
  def customTools(body: Json): Set[String] =
    body.field("tools").map(_.list).getOrElse(Vector.empty)
      .filter(_.field("type").exists(_.string == "custom")).flatMap(_.field("name").map(_.string)).toSet

  private def tool(t: Json): Option[Json] =
    (t.field("type").map(_.string).getOrElse("function"), t.field("name").map(_.string)) match
      case ("function", Some(name)) => Some(Json.obj("type" -> s("function"), "function" -> Json.obj(
        Seq("name" -> s(name)) ++ t.field("description").map("description" -> _) ++
          Seq("parameters" -> t.field("parameters").getOrElse(Json.obj("type" -> s("object"))))*)))
      case ("custom", Some(name)) => Some(Json.obj("type" -> s("function"), "function" -> Json.obj(
        "name" -> s(name), "description" -> s(t.field("description").map(_.string).getOrElse("")),
        "parameters" -> customParams)))
      case _ => None // tool namespaces, web_search, local_shell: hosted tools a local model has not

  /** THE REQUEST as a chat request: `instructions` and `developer` messages system ones; `function_call` items an
   * assistant's tool calls (consecutive ones one message), their outputs tool messages; reasoning items dropped */
  def chat(body: Json): Json =
    val items = body.field("input") match
      case Some(Json.Str(t)) => Vector(Json.obj("type" -> s("message"), "role" -> s("user"), "content" -> s(t)))
      case Some(Json.Arr(xs)) => xs
      case _ => Vector.empty
    val out = Vector.newBuilder[Json]
    body.field("instructions").map(_.string).filter(_.nonEmpty).foreach(t =>
      out += Json.obj("role" -> s("system"), "content" -> s(t)))
    var calls = Vector.empty[Json]
    def flush(): Unit = if calls.nonEmpty then
      out += Json.obj("role" -> s("assistant"), "content" -> s(""), "tool_calls" -> Json.Arr(calls))
      calls = Vector.empty
    items.foreach { it =>
      it.field("type").map(_.string).getOrElse("message") match
        case "message" =>
          flush()
          val role = it.field("role").map(_.string).getOrElse("user") match
            case "developer" => "system"
            case r => r
          out += Json.obj("role" -> s(role), "content" -> s(textOf(it("content"))))
        case "function_call" | "custom_tool_call" =>
          val args = it.field("arguments").map(_.string)
            .getOrElse(Json.obj("input" -> s(it.field("input").map(_.string).getOrElse(""))).render)
          calls :+= Json.obj("id" -> s(it.field("call_id").map(_.string).getOrElse("call")),
            "type" -> s("function"), "function" -> Json.obj("name" -> it("name"), "arguments" -> s(args)))
        case "function_call_output" | "custom_tool_call_output" =>
          flush()
          val output = it("output") match
            case Json.Str(t) => t
            case o => textOf(o) match { case "" => o.render; case t => t }
          out += Json.obj("role" -> s("tool"), "tool_call_id" -> it("call_id"), "content" -> s(output))
        case _ => ()
    }
    flush()
    // the instructions and the developer messages that lead are one system prompt: a second system message would
    // be read as the user's (`Ask.systemFirst`)
    val all = out.result()
    val lead = all.takeWhile(_("role") == s("system"))
    val messages = if lead.size < 2 then all
      else Json.obj("role" -> s("system"), "content" -> s(lead.map(_("content").string).mkString("\n\n"))) +:
        all.drop(lead.size)
    val tools = body.field("tools").map(_.list).getOrElse(Vector.empty).flatMap(tool)
    val effort = body.field("reasoning").flatMap(_.field("effort")).filter(_ != s("minimal"))
    Json.obj((Seq("messages" -> Json.Arr(messages)) ++ body.field("model").map("model" -> _) ++
      (if tools.nonEmpty then Seq("tools" -> Json.Arr(tools)) else Nil) ++
      body.field("max_output_tokens").map("max_tokens" -> _) ++
      body.field("temperature").map("temperature" -> _) ++ body.field("top_p").map("top_p" -> _) ++
      effort.map("reasoning_effort" -> _) ++ format(body).map("response_format" -> _))*)

  /** the answer's format (`text.format`) as the chat API writes it: a schema's name, schema, strict one level down */
  private def format(body: Json): Option[Json] =
    body.field("text").flatMap(_.field("format")).filter(_.field("type").exists(_ != s("text"))).map {
      case f: Json.Obj if f.field("type").contains(s("json_schema")) && !f.has("json_schema") =>
        Json.obj("type" -> s("json_schema"), "json_schema" -> f.without("type"))
      case f => f
    }

  // ---- the turn's output

  def messageItem(id: String, text: String): Json =
    Json.obj("type" -> s("message"), "id" -> s(s"msg_$id"), "status" -> s("completed"), "role" -> s("assistant"),
      "content" -> Json.arr(Json.obj("type" -> s("output_text"), "text" -> s(text), "annotations" -> Json.arr())))

  /** a tool call as an item: a function call, or a custom tool's call (its `input` unwrapped) */
  def callItem(id: String, k: Int, c: ToolCall, custom: Set[String]): Json =
    val callId = s"call_${id}_$k"
    if custom(c.name) then
      val input = c.arguments.field("input").map(_ match { case Json.Str(t) => t; case o => o.render })
        .getOrElse(c.arguments match { case Json.Str(t) => t; case o => o.render })
      Json.obj("type" -> s("custom_tool_call"), "id" -> s(s"ctc_${id}_$k"), "status" -> s("completed"),
        "call_id" -> s(callId), "name" -> s(c.name), "input" -> s(input))
    else Json.obj("type" -> s("function_call"), "id" -> s(s"fc_${id}_$k"), "status" -> s("completed"),
      "call_id" -> s(callId), "name" -> s(c.name), "arguments" -> s(c.arguments.render))

  def items(id: String, f: Finished, custom: Set[String]): Vector[Json] =
    (if f.reply.content.nonEmpty then Vector(messageItem(id, f.reply.content)) else Vector.empty) ++
      f.reply.toolCalls.zipWithIndex.map((c, k) => callItem(id, k, c, custom))

  def usage(f: Finished): Json =
    Json.obj("input_tokens" -> n(f.timing.promptTokens), "output_tokens" -> n(f.timing.tokens),
      "total_tokens" -> n(f.timing.promptTokens + f.timing.tokens),
      "input_tokens_details" -> Json.obj("cached_tokens" -> n(f.timing.cachedTokens)))

  def response(id: String, model: String, created: Long, status: String, output: Vector[Json],
      usage: Option[Json]): Json =
    Json.obj((Seq("id" -> s(s"resp_$id"), "object" -> s("response"), "created_at" -> n(created),
      "status" -> s(status), "model" -> s(model), "output" -> Json.Arr(output)) ++ usage.map("usage" -> _))*)

  /** an event of the stream; `seq` its sequence number */
  def event(name: String, seq: Int, fields: (String, Json)*): String =
    s"event: $name\ndata: ${Json.obj((Seq("type" -> s(name), "sequence_number" -> n(seq)) ++ fields)*).render}\n\n"
