package okay.llm

import okay.effects.json.Json

import okay.scala3.*
import okay.scala3.std.*


/** the gateway's programs under handlers of their own: a fake model, a response collected, virtual time */
class GatewaySuite extends munit.FunSuite:
  type Gw[X] = (Llm + Http + Clock + Fresh + Log)[X]
  private def call(method: String, path: String, body: String, answer: String = "The capital is Paris.")
      : (Int, String, String) =
    val req = Request(method, path, Map.empty, body)
    val (_, (_, (resp, _))) =
      run(Log.collect()(Fresh.from(0)(Clock.virtual(1_700_000_000_000L)(Http.collect(
        Llm.fake(_ => answer)(Gateway.route[Gw](req)))))))
    resp
  private def events(body: String): Vector[Json] =
    body.split("\n\n").toVector.flatMap(_.linesIterator.find(_.startsWith("data: ")).map(_.drop(6)))
      .filter(_ != "[DONE]").map(Json.fromText)

  private val chat = """{"model": "m", "messages": [{"role": "user", "content": "Capital of France?"}]}"""
  private val weather = """{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object",
    "properties": {"city": {"type": "string"}}}}}"""
  private val toolAnswer = "Checking. <tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}" +
    "\n</tool_call>"

  test("OpenAI: a whole response"):
    val (status, _, body) = call("POST", "/v1/chat/completions", chat)
    assertEquals(status, 200)
    val j = Json.fromText(body)
    assertEquals(j("choices").list.head("message")("content").string, "The capital is Paris.")
    assertEquals(j("choices").list.head("finish_reason").string, "stop")
    assertEquals(j("object").string, "chat.completion")

  test("OpenAI: n answers to one prompt, one choice each, the prompt counted once"):
    val one = Json.fromText(call("POST", "/v1/chat/completions", chat)._3)
    val j = Json.fromText(call("POST", "/v1/chat/completions", chat.dropRight(1) + """, "n": 3}""")._3)
    val choices = j("choices").list
    assertEquals(choices.map(_("index").int), Vector(0, 1, 2))
    assertEquals(choices.map(_("message")("content").string).distinct, Vector("The capital is Paris."))
    assertEquals(j("usage")("prompt_tokens").int, one("usage")("prompt_tokens").int)
    assertEquals(j("usage")("completion_tokens").int, 3 * one("usage")("completion_tokens").int)
    // a stream takes no `n`: one answer, as before
    assertEquals(call("POST", "/v1/chat/completions", chat.dropRight(1) + """, "n": 3, "stream": true}""")._1, 200)

  test("OpenAI: a stream, its deltas the answer, [DONE] last"):
    val (status, kind, body) = call("POST", "/v1/chat/completions",
      chat.dropRight(1) + """, "stream": true, "stream_options": {"include_usage": true}}""")
    assertEquals((status, kind), (200, "text/event-stream"))
    val es = events(body)
    val text = es.flatMap(_("choices").list.headOption).flatMap(_("delta").field("content")).map(_.string).mkString
    assertEquals(text, "The capital is Paris.")
    assertEquals(es.flatMap(_("choices").list.headOption).flatMap(_.field("finish_reason")).map(_.string),
      Vector("stop"))
    assert(es.last.field("usage").isDefined)
    assert(body.endsWith("data: [DONE]\n\n"))

  test("OpenAI: a tool called"):
    val req = chat.dropRight(1) + s""", "tools": [$weather]}"""
    val j = Json.fromText(call("POST", "/v1/chat/completions", req, toolAnswer)._3)
    val choice = j("choices").list.head
    assertEquals(choice("finish_reason").string, "tool_calls")
    assertEquals(choice("message")("content").string, "Checking.")
    val f = choice("message")("tool_calls").list.head("function")
    assertEquals((f("name").string, Json.fromText(f("arguments").string)),
      ("get_weather", Json.fromText("""{"city":"Paris"}""")))
    // streamed: the text before the call, then the call, the reason
    val es = events(call("POST", "/v1/chat/completions", req.dropRight(1) + """, "stream": true}""", toolAnswer)._3)
    val deltas = es.flatMap(_("choices").list.headOption).map(_("delta"))
    assertEquals(deltas.flatMap(_.field("content")).map(_.string).mkString, "Checking. ")
    assert(deltas.exists(_.field("tool_calls").isDefined))

  test("Anthropic: a whole message, and a tool used"):
    val req = """{"model": "m", "max_tokens": 64, "system": "Be brief.",
      "messages": [{"role": "user", "content": [{"type": "text", "text": "Capital of France?"}]}]}"""
    val m = Json.fromText(call("POST", "/v1/messages", req)._3)
    assertEquals(m("content").list.map(b => b("type").string -> b("text").string),
      Vector("text" -> "The capital is Paris."))
    assertEquals(m("stop_reason").string, "end_turn")
    assertEquals(m("model").string, "m")   // as the request named it
    val t = Json.fromText(call("POST", "/v1/messages", req.dropRight(1) +
      """, "tools": [{"name": "get_weather", "input_schema": {"type": "object"}}]}""", toolAnswer)._3)
    assertEquals(t("stop_reason").string, "tool_use")
    assertEquals(t("content").list.map(_("type").string), Vector("text", "tool_use"))
    assertEquals(t("content").list(1)("input"), Json.fromText("""{"city":"Paris"}"""))

  test("Anthropic: a stream's events in order, thinking in its own block"):
    val req = """{"model": "m", "max_tokens": 64, "stream": true, "thinking": {"type": "enabled"},
      "messages": [{"role": "user", "content": "Capital?"}]}"""
    val es = events(call("POST", "/v1/messages", req, "Hm, France. </think>\n\nParis it is.")._3)
    assertEquals(es.map(_("type").string), Vector("message_start", "content_block_start", "content_block_delta",
      "content_block_delta", "content_block_stop", "content_block_start", "content_block_delta",
      "content_block_delta", "content_block_delta", "content_block_stop", "message_delta", "message_stop"))
    val thinking = es.filter(e => e.field("delta").exists(_("type") == Json.Str("thinking_delta")))
    assertEquals(thinking.map(_("delta")("thinking").string).mkString, "Hm, France. ")
    val text = es.filter(e => e.field("delta").exists(_("type") == Json.Str("text_delta")))
    assertEquals(text.map(_("delta")("text").string).mkString, "Paris it is.")

  test("count_tokens, models, errors"):
    assert(Json.fromText(call("POST", "/v1/messages/count_tokens",
      """{"model": "m", "messages": [{"role": "user", "content": "hello there"}]}""")._3)("input_tokens").int > 0)
    val models = Json.fromText(call("GET", "/v1/models", "")._3)("data").list.head
    assertEquals(models("id").string, "fake")
    assertEquals(models("display_name").string, "fake")   // Anthropic's list, as rozum reads it
    assertEquals(call("POST", "/v1/chat/completions", "{not json")._1, 400)
    assertEquals(call("GET", "/nowhere", "")._1, 404)

  test("the streamer holds a tag's beginning until it is whole"):
    val s = Streamer(thinking = true)
    val parts = "thinking hard</think>\n\nanswer<tool_call>{}".map(_.toString).flatMap(s.push) ++ s.flush()
    val thinking = parts.collect { case Streamer.Part.Thinking(t) => t }.mkString
    val text = parts.collect { case Streamer.Part.Text(t) => t }.mkString
    assertEquals((thinking, text), ("thinking hard", "answer"))

  test("a system message mid-conversation stays where it is, as a user's: the prompt's beginning unchanged"):
    val a = Anthropic.ask(Json.fromText("""{"max_tokens": 8, "system": [{"type": "text", "text": "You are helpful."}],
      "messages": [{"role": "user", "content": "hi"}, {"role": "system", "content": [{"type": "text",
      "text": "# Environment"}]}, {"role": "assistant", "content": "hello"}]}"""))
    assertEquals(a.messages.map(m => m("role").string -> m("content").string), Vector(
      "system" -> "You are helpful.", "user" -> "hi", "user" -> "# Environment", "assistant" -> "hello"))

  test("Claude Code's billing header is no part of the prompt"):
    val a = Anthropic.ask(Json.fromText("""{"max_tokens": 8, "system": [{"type": "text",
      "text": "x-anthropic-billing-header: cc_version=2.1.311.69e; cc_entrypoint=sdk-cli;"},
      {"type": "text", "text": "You are an agent."}], "messages": [{"role": "user", "content": "hi"}]}"""))
    assertEquals(a.messages.head("content").string, "You are an agent.")

  test("a request's sampling, each field unset when it says none"):
    val a = OpenAi.ask(Json.fromText("""{"messages": [], "temperature": 0.7, "top_p": 0.8, "seed": 5}"""))
    assertEquals(a.sampling, Sampling(Some(0.7), Some(0.8), None, Some(5L)))
    assertEquals(Anthropic.ask(Json.fromText("""{"messages": [], "top_k": 20}""")).sampling,
      Sampling(None, None, Some(20), None))
    assertEquals(OpenAi.ask(Json.fromText("""{"messages": [], "presence_penalty": 1.5}""")).sampling,
      Sampling(presencePenalty = Some(1.5)))

  test("a message's pictures kept with its texts, in order; a message of texts alone is one text"):
    val a = OpenAi.ask(Json.fromText("""{"messages": [{"role": "user", "content": [
      {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
      {"type": "text", "text": "What is drawn?"}]},
      {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]}"""))
    assertEquals(a.messages(0)("content").list.map(_("type").string), Vector("image_url", "text"))
    assertEquals(a.messages(1)("content").string, "ab")

  test("the model a request names, for a backend of several"):
    assertEquals(Anthropic.ask(Json.fromText("""{"model": "a/b", "messages": []}""")).model, Some("a/b"))
    assertEquals(OpenAi.ask(Json.fromText("""{"messages": []}""")).model, None)

  test("the log has what was asked for, not the polls of whoever watches"):
    def lines(method: String, path: String): Seq[String] =
      run(Log.collect()(Fresh.from(0)(Clock.virtual(1L)(Http.collect(
        Llm.fake(_ => "")(Gateway.route[Gw](Request(method, path, Map.empty, ""))))))))._1.map(_.toString)
    assertEquals(lines("GET", "/health"), Nil)
    assertEquals(lines("GET", "/v1/models"), Nil)
    assert(lines("GET", "/v1/nothing").exists(_.contains("GET /v1/nothing")))
    assert(lines("POST", "/v1/messages").exists(_.contains("POST /v1/messages")))

  test("the log line: a short answer by its time, a long one by its tokens a second"):
    assertEquals(Gateway.report(Timing(536, 170000000L, 6, 17000000000L, 535)),
      "536 in (535 cached), prefill 170 ms; 6 out, in 17.0 s")
    assertEquals(Gateway.report(Timing(499, 189000000L, 1500, 71380000000L, 498)),
      "499 in (498 cached), prefill 189 ms; 1500 out, 21.0 tok/s")
    // a crowded gateway: most of the time to the first token was waiting, the prompt's own work said apart
    assertEquals(Gateway.report(Timing(17013, 3206732000000L, 69, 4600000000L, 0, 198116000000L)),
      "17013 in, prefill 3206732 ms (work 198116 ms); 69 out, 14.8 tok/s")
    // waiting under a second is not worth a word
    assertEquals(Gateway.report(Timing(536, 170000000L, 6, 17000000000L, 535, 100000000L)),
      "536 in (535 cached), prefill 170 ms; 6 out, in 17.0 s")

  // ---- OpenAI's Responses (codex)

  private val responsesReq = """{"model": "m", "instructions": "You are codex.", "input": [
    {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "rules"}]},
    {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Capital of France?"}]}]}"""

  test("Responses: a request is the chat request it means — instructions, developer, calls and their outputs"):
    val c = Responses.chat(Json.fromText("""{"model": "m", "instructions": "You are codex.", "input": [
      {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "rules"}]},
      {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "run ls"}]},
      {"type": "reasoning", "summary": []},
      {"type": "function_call", "call_id": "c1", "name": "shell", "arguments": "{\"cmd\":\"ls\"}"},
      {"type": "function_call_output", "call_id": "c1", "output": "a.txt"}],
      "tools": [{"type": "function", "name": "shell", "parameters": {"type": "object"}},
        {"type": "custom", "name": "apply_patch", "description": "patch"}, {"type": "web_search"},
        {"type": "namespace", "name": "ns", "tools": []}], "max_output_tokens": 77}"""))
    assertEquals(c("messages").list.map(_("role").string), Vector("system", "user", "assistant", "tool"))
    assertEquals(c("messages").list.head("content").string, "You are codex.\n\nrules")
    assertEquals(c("messages").list(2)("tool_calls").list.head("function")("name").string, "shell")
    assertEquals(c("tools").list.map(_("function")("name").string), Vector("shell", "apply_patch"))
    assertEquals(c("max_tokens").int, 77)
    // the same Ask as the chat request would be
    assertEquals(OpenAi.ask(c).messages.map(_("role").string), Vector("system", "user", "assistant", "tool"))

  test("Responses: the answer's format is the chat request's response_format"):
    def format(text: String) =
      OpenAi.ask(Responses.chat(Json.fromText(s"""{"input": "hi", "text": $text}"""))).format.map(_.render)
    assertEquals(format("""{"format":{"type":"json_schema","name":"n","strict":true,"schema":{"type":"object"}}}"""),
      Some("""{"type":"json_schema","json_schema":{"name":"n","strict":true,"schema":{"type":"object"}}}"""))
    assertEquals(format("""{"format":{"type":"json_object"}}"""), Some("""{"type":"json_object"}"""))
    assertEquals(format("""{"format":{"type":"text"}}"""), None)
    assertEquals(format("""{"verbosity":"low"}"""), None)

  test("Responses: a whole response, its text a message item"):
    val (status, _, body) = call("POST", "/v1/responses", responsesReq)
    assertEquals(status, 200)
    val j = Json.fromText(body)
    assertEquals((j("object").string, j("status").string), ("response", "completed"))
    assertEquals(j("output").list.head("content").list.head("text").string, "The capital is Paris.")
    assert(j("usage").field("total_tokens").isDefined)

  test("Responses: a stream — created, the text's deltas, the item done, completed last"):
    val (status, kind, body) = call("POST", "/v1/responses", responsesReq.dropRight(1) + """, "stream": true}""")
    assertEquals((status, kind), (200, "text/event-stream"))
    val es = events(body)
    assertEquals(es.head("type").string, "response.created")
    assertEquals(es.last("type").string, "response.completed")
    assertEquals(es.filter(_("type") == Json.Str("response.output_text.delta")).map(_("delta").string).mkString,
      "The capital is Paris.")
    assertEquals(es.map(_("sequence_number").int), es.indices.toVector)
    val done = es.find(_("type") == Json.Str("response.output_item.done")).get
    assertEquals(done("item")("content").list.head("text").string, "The capital is Paris.")
    assertEquals(es.last("response")("output").list.size, 1)

  test("Responses: a tool called is a function_call item; a custom tool's call its input unwrapped"):
    val req = responsesReq.dropRight(1) +
      """, "tools": [{"type": "function", "name": "get_weather", "parameters": {"type": "object"}}]}"""
    val j = Json.fromText(call("POST", "/v1/responses", req, toolAnswer)._3)
    val call1 = j("output").list.last
    assertEquals((call1("type").string, call1("name").string), ("function_call", "get_weather"))
    assertEquals(Json.fromText(call1("arguments").string), Json.fromText("""{"city":"Paris"}"""))
    assertEquals(j("output").list.head("content").list.head("text").string, "Checking.")
    val patch = "<tool_call>\n{\"name\": \"apply_patch\", \"arguments\": {\"input\": \"*** Begin Patch\"}}\n</tool_call>"
    val custom = responsesReq.dropRight(1) + """, "tools": [{"type": "custom", "name": "apply_patch"}]}"""
    val es = events(call("POST", "/v1/responses", custom.dropRight(1) + """, "stream": true}""", patch)._3)
    val item = es.find(_("type") == Json.Str("response.output_item.done")).get("item")
    assertEquals((item("type").string, item("input").string), ("custom_tool_call", "*** Begin Patch"))
