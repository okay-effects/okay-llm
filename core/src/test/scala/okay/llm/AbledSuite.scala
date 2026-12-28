package okay.llm

import okay.effects.json.Json
import okay.scala3.*
import okay.scala3.std.*

/** a model with abilities, without a model: a scripted one, seen through both of the gateway's APIs */
class AbledSuite extends munit.FunSuite:
  type Gw[X] = (Llm + Http + Clock + Fresh + Log)[X]

  /** answers in turn, a few characters a piece (a tag is cut anywhere); keeps what it was asked */
  private final class Script(answers: String*) extends Llm.Backend:
    var asked = Vector.empty[Ask]
    def name = "script"
    def count(ask: Ask) = 1
    def start(ask: Ask) =
      val answer = answers(math.min(asked.size, answers.size - 1))
      asked :+= ask
      new Llm.Generation:
        private val left = answer.grouped(3)
        def next() = left.nextOption()
        def text = answer
        def timing = Timing(10, 1, 5, 1)
        def byStop = true
        def close() = ()

  private def spec(name: String) = Json.fromText(
    s"""{"type":"function","function":{"name":"$name","parameters":{"type":"object","properties":{}}}}""")
  private var ran = Vector.empty[Json]
  private val solve = Own(spec("solve"), a => { ran :+= a; "42, proved" })
  private def calls(name: String) = s"<tool_call>\n{\"name\": \"$name\", \"arguments\": {\"task\": \"6*7\"}}\n</tool_call>"

  private def post(path: String, model: Llm.Backend, body: String): String =
    val (_, (_, ((_, _, got), _))) = run(Log.collect()(Fresh.from(0)(Clock.virtual(1L)(Http.collect(
      Llm.on(model)(Gateway.route[Gw](Request("POST", path, Map.empty, body))))))))
    got
  private def openAi(model: Llm.Backend, more: String = "") = Json.fromText(post("/v1/chat/completions", model,
    s"""{"messages":[{"role":"user","content":"6*7?"}]$more}"""))("choices").list.head

  override def beforeEach(c: BeforeEach): Unit = ran = Vector.empty

  test("the model's own call is answered inside the turn; the client sees one answer and no call"):
    val m = Script("Let me see. " + calls("solve"), "It is 42.")
    val got = openAi(Abled(m, Vector(solve)))
    assertEquals(got("message")("content").string, "Let me see.\n\nIt is 42.")
    assertEquals(got("message").field("tool_calls"), None)
    assertEquals(got("finish_reason").string, "stop")
    assertEquals(ran.map(_("task").string), Vector("6*7"))
    assertEquals(m.asked(1).messages.map(_("role").string), Vector("user", "assistant", "tool"))
    assertEquals(m.asked(1).messages.last("content").string, "42, proved")

  test("a turn that only says the question again is begun once more, and its reader never sees that"):
    val m = Script(calls("solve"), " 6*7?\n", "It is 42.")
    assertEquals(openAi(Abled(m, Vector(solve)))("message")("content").string, "It is 42.")
    assertEquals(m.asked.map(_.tools.size), Vector(1, 1, 0))
    val streamed = post("/v1/chat/completions", Abled(Script(calls("solve"), "6*7?", "It is 42."), Vector(solve)),
      """{"stream":true,"messages":[{"role":"user","content":"6*7?"}]}""")
    assert(!streamed.contains("7?") && streamed.contains("2."), streamed)
    // the same when something was computed before the model began
    val told = Abled.First.Told(ToolCall("solve", Json.obj("task" -> Json.Str("6*7?"))), "42")
    val before = Script(calls("solve"), "6*7?", "It is 42.")
    assertEquals(openAi(Abled(before, Vector(solve), _ => told))("message")("content").string, "It is 42.")
    val atOnce = Script("6*7?", "It is 42.")
    assertEquals(openAi(Abled(atOnce, Vector(solve), _ => told))("message")("content").string, "It is 42.")
    // what begins as the question does, or is a part of it, is an answer
    for answer <- Vector("6*7? It is 42.", "6", "6*7 is 42") do
      val s = Script(calls("solve"), answer)
      assertEquals(openAi(Abled(s, Vector(solve)))("message")("content").string, answer)
      assertEquals(s.asked.size, 2)
    // with no call of ours the model's words are its own
    assertEquals(openAi(Abled(Script("6*7?"), Vector(solve)))("message")("content").string, "6*7?")

  test("a stream of either API carries the same text and never the call"):
    for path <- Seq("/v1/chat/completions", "/v1/messages") do
      val got = post(path, Abled(Script("Let me see. " + calls("solve"), "It is 42."), Vector(solve)),
        """{"stream":true,"max_tokens":99,"messages":[{"role":"user","content":"6*7?"}]}""")
      val text = got.linesIterator.filter(l => l.startsWith("data: {")).map(l => Json.fromText(l.drop(6))).flatMap(j =>
        j.field("choices").flatMap(_.list.headOption).flatMap(_("delta").field("content"))
          .orElse(j.field("delta").flatMap(_.field("text")))).map(_.string).mkString
      assertEquals(text.replaceAll("\\s+", " ").trim, "Let me see. It is 42.", path)
      assert(!got.contains("solve"), path)

  test("the client's tools stay the client's, before an ability and after it"):
    val tools = s""","tools":[${spec("read").render}]"""
    val direct = openAi(Abled(Script(calls("read")), Vector(solve)), tools)
    assertEquals(direct("message")("tool_calls").list.head("function")("name").string, "read")
    assertEquals(ran, Vector.empty)
    val m = Script(calls("solve"), calls("read"))
    val after = openAi(Abled(m, Vector(solve)), tools)
    assertEquals(after("message")("tool_calls").list.map(_("function")("name").string), Vector("read"))
    assertEquals(after("finish_reason").string, "tool_calls")
    assertEquals(m.asked.head.tools.map(_("function")("name").string), Vector("read", "solve"))

  test("called beside a client's tool, the ability goes first and the client's call is made again"):
    val got = openAi(Abled(Script(calls("solve") + calls("read"), calls("read")), Vector(solve)),
      s""","tools":[${spec("read").render}]""")
    assertEquals(ran.size, 1)
    assertEquals(got("message")("tool_calls").list.size, 1)

  test("a side request and a request with a format are left as they came"):
    val m = Script("A title")
    Abled(m, Vector(solve)).start(Ask(Vector(
      Json.obj("role" -> Json.Str("system"), "content" -> Json.Str("Write a title")))))
    Abled(m, Vector(solve)).start(Programs.user("x").copy(format = Some(Json.obj())))
    assertEquals(m.asked.map(_.tools), Vector(Vector.empty, Vector.empty))

  test("a failure is told to the model; calls without end are stopped"):
    val m = Script(calls("solve"), "I could not.")
    assertEquals(openAi(Abled(m, Vector(Own(spec("solve"), _ => sys.error("no room")))))("message")("content").string,
      "I could not.")
    assertEquals(m.asked(1).messages.last("content").string, "solve failed: no room")
    val endless = Script(calls("solve"))
    val got = openAi(Abled(endless, Vector(solve), most = 2))
    // asked, the call, the call again; then without tools
    assertEquals((ran.size, endless.asked.size), (1, 4), "the same call is answered once")
    assertEquals(endless.asked.map(_.tools.size), Vector(1, 1, 1, 0))
    var slow = 0
    val long = Script(calls("solve"))
    val _ = openAi(Abled(long, Vector(Own(spec("solve"), _ => { slow += 1; Thread.sleep(5); "?" })), seconds = 0))
    assertEquals((slow, long.asked.size), (1, 4), "no time left for another call; then without tools")
    assertEquals(got("message").field("tool_calls"), None)

  test("a turn is never empty: calls to the end, and it is asked once more without the tools"):
    val m = Script(calls("solve"), calls("solve"), calls("solve"), "Here it is.")
    val got = openAi(Abled(m, Vector(solve)), s""","tools":[${spec("read").render}]""")
    assertEquals(got("message")("content").string, "Here it is.")
    assertEquals(m.asked.map(_.tools.map(_("function")("name").string)),
      Vector.fill(3)(Vector("read", "solve")) :+ Vector("read"))
    val again = m.asked(2).messages.last("content").string
    assert(again.startsWith("42, proved\nThis very call"), again)
    val silent = Script(calls("solve"), "", "42.")
    assertEquals(openAi(Abled(silent, Vector(solve)))("message")("content").string, "42.")
    val nothing = Script("")
    val _ = openAi(Abled(nothing, Vector(solve)))
    assertEquals(nothing.asked.size, 1, "a model that said nothing and called nothing is not asked again")

  test("thinking: the first round's is shown as thinking, a later round's does not leak into the text"):
    val m = Script("hm</think>" + calls("solve"), "now I know</think>It is 42.")
    val got = post("/v1/chat/completions", Abled(m, Vector(solve)), """{"stream":true,"reasoning_effort":"low",
      "messages":[{"role":"user","content":"6*7?"}]}""")
    assert(!got.contains("now I know"), got)
    val parts = got.linesIterator.filter(_.startsWith("data: {")).map(l => Json.fromText(l.drop(6)))
      .flatMap(_("choices").list.headOption).map(_("delta")).toVector
    assertEquals(parts.flatMap(_.field("content")).map(_.string).mkString, "It is 42.")
    assertEquals(parts.flatMap(_.field("reasoning_content")).map(_.string).mkString, "hm")

  test("before the model: a message answered without it, or told to it as its own call"):
    val m = Script("As computed: 42.")
    val said = Abled(m, Vector(solve), _ => Abled.First.Said("ANSWER: 42"))
    assertEquals(openAi(said)("message")("content").string, "ANSWER: 42")
    val stream = post("/v1/messages", said, """{"stream":true,"max_tokens":9,"thinking":{"type":"enabled"},
      "messages":[{"role":"user","content":"6*7?"}]}""")
    assert(stream.contains("ANSWER: 42"), stream)
    assertEquals(m.asked, Vector.empty)
    val told = Abled(m, Vector(solve), a => Abled.First.Told(ToolCall("solve", Json.obj()), "42"))
    assertEquals(openAi(told)("message")("content").string, "As computed: 42.")
    assertEquals(m.asked.head.messages.map(_("role").string), Vector("user", "assistant", "tool"))

  test("told all that is asked: no tools for the first question of a chat, all as ever for an agent or a long chat"):
    def tools(rest: String, messages: String) =
      val m = Script("42.")
      val b = Abled(m, Vector(solve), _ => Abled.First.Told(ToolCall("solve", Json.obj()), "42", all = true))
      val _ = post("/v1/chat/completions", b, s"""{"messages":[$messages]$rest}""")
      m.asked.head.tools.map(_("function")("name").string).toVector
    val user = """{"role":"user","content":"6*7?"}"""
    assertEquals(tools("", user), Vector.empty)
    assertEquals(tools(s""","tools":[${spec("read").render}]""", user), Vector("read", "solve"))
    assertEquals(tools("", s"""$user,{"role":"assistant","content":"42"},$user"""), Vector("solve"))
    // it calls all the same: answered here, never the client's
    val calling = Script(calls("solve"), "It is 42.")
    val b = Abled(calling, Vector(solve), _ => Abled.First.Told(ToolCall("solve", Json.obj()), "42", all = true))
    val got = openAi(b)("message")
    assertEquals(got("content").string, "It is 42.")
    assertEquals(got.field("tool_calls"), None)

  test("the user's words: not a tool's result, not what a client adds"):
    def of(messages: (String, String)*) = Abled.asked(Ask(messages.toVector.map((r, c) =>
      Json.obj("role" -> Json.Str(r), "content" -> Json.Str(c)))))
    assertEquals(of("system" -> "s", "user" -> "a", "assistant" -> "b", "user" -> "c"), Some("c"))
    assertEquals(of("user" -> "a", "assistant" -> "", "tool" -> "r"), None)
    assertEquals(of("user" -> "a", "assistant" -> "", "tool" -> "r", "user" -> "<system-reminder>x</system-reminder>"),
      None)
    assertEquals(of("user" -> "<system-reminder>x\ny</system-reminder>", "user" -> "6*7?", "user" -> "env"), Some("6*7?"))
    // codex: its environment as a message of its own before the question
    assertEquals(of("user" -> "<environment_context>\n  <cwd>/x</cwd>\n</environment_context>", "user" -> "6*7?"),
      Some("6*7?"))
