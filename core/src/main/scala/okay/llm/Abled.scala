package okay.llm

import okay.effects.json.Json

/** A TOOL OF THE MODEL'S OWN, not of the client: `spec` as a chat template takes it (`{"type": "function", …}`), and
 * what answers a call, in the words the model reads next. Its failure is an answer too, never an exception */
final case class Own(spec: Json, answer: Json => String):
  def name: String = spec("function")("name").string

/**
 * A MODEL WITH ABILITIES (okay-weft specs/abilities.md): a backend whose model may call tools the client neither gave
 * nor sees. A call of one is answered here and the generation goes on, so to every client, of either API, it is one
 * turn of one model. The client's own tools pass through as before.
 *
 * `before` looks at a user's message before the model does: it may answer it, or have an ability's answer put before
 * the model as if the model had called it. So a model that calls no tools has its abilities too.
 *
 * A request with a system message and no tools (an agent's title or summary) or with a format of its own is left as
 * it came. At most `most` rounds of calls a turn, and `seconds` of answering them: then the model is told to finish with
 * what it has. The same call made again has the same answer and ends the calls (a model asked nothing made one up and
 * called `solve` on it for ten minutes, a minute a call). A turn that would end with nothing said is begun once more
 * without the tools: a model went on calling until it could not, and its reader got an empty answer. So is one that
 * would only say the user's message again: having read what was computed, a model wrote the question and stopped.
 */
final class Abled(inner: Llm.Backend, own: Vector[Own], before: Ask => Abled.First = _ => Abled.First.Pass,
    most: Int = 6, seconds: Int = 120) extends Llm.Backend:

  def name: String = inner.name
  override def models: Vector[String] = inner.models
  def count(ask: Ask): Int = inner.count(equipped(ask))
  def start(ask: Ask): Llm.Generation =
    if !takes(ask) then inner.start(ask)
    else
      val question = Abled.asked(ask)
      (if question.isEmpty then Abled.First.Pass else before(ask)) match
        case Abled.First.Pass => Turn(equipped(ask), question.getOrElse(""), helped = false)
        case Abled.First.Said(text) => Abled.said(text)
        case Abled.First.Told(call, answer, all) =>
          val told = Abled.told(ask, "", Vector(call), Vector(answer))
          Turn(if all && alone(ask) then told else equipped(told), question.getOrElse(""), helped = true)

  /** the first question of a chat with no tools of a client: the own tools left out cost it nothing. The tools stand at
   * the head of a prompt: without them an agent's context, or a long chat, would be read anew */
  private def alone(ask: Ask): Boolean =
    ask.tools.isEmpty && !ask.messages.exists(_("role") == Json.Str("assistant"))

  private def takes(ask: Ask): Boolean =
    own.nonEmpty && ask.format.isEmpty &&
      (ask.tools.nonEmpty || !ask.messages.exists(_("role") == Json.Str("system")))

  /** the model's own tools last: what a client's requests share from the start stays shared. A client's tool of the
   * same name wins */
  private def equipped(ask: Ask): Ask =
    if !takes(ask) then ask else ask.copy(tools = ask.tools ++ mineBeside(ask.tools).map(_.spec))
  private def mineBeside(tools: Seq[Json]): Vector[Own] =
    val theirs = tools.filterNot(t => own.exists(_.spec == t))
      .flatMap(t => t.field("function").flatMap(_.field("name"))).map(_.string).toSet
    own.filterNot(o => theirs(o.name))

  /** `helped`: an ability answered before the model began */
  private final class Turn(first: Ask, question: String, helped: Boolean) extends Llm.Generation:
    // also when they are not in the prompt: a call made after the example of the one told is answered, not the client's
    private val offered = mineBeside(first.tools).map(o => o.name -> o).toMap
    private var ask = first
    private var gen = inner.start(first)
    private var round = 0
    private var answering = 0L
    private val answered = scala.collection.mutable.Map.empty[(String, Json), String]
    private var over = false
    private var said = Vector.empty[Reply]
    private var spent = Vector.empty[Timing]
    private val shown = new StringBuilder
    /** text not shown yet: a tool call, or what may begin one */
    private val held = new StringBuilder
    /** a later round's thinking is not shown: the client's reader is past the turn's `</think>` */
    private var hidden = false
    private var unarmed = false

    def next(): Option[String] =
      var out = ""
      while out.isEmpty && !over do
        gen.next() match
          case Some(piece) => held.append(piece); out = open()
          case None => out = ended()
      if out.isEmpty then None else { shown.append(out); Some(out) }

    /** what of the held text can be shown */
    private def open(): String =
      if hidden then
        val at = held.indexOf(Close)
        if at < 0 then return ""
        held.delete(0, at + Close.length)
        hidden = false
      val at = held.indexOf(Call)
      val upTo = if at >= 0 then at else held.length - tail(held)
      val s = held.substring(0, upTo)
      // the question again, so far: shown when the text goes another way, or ends as a part of it
      if (helped || round > 0) && !unarmed && shown.isEmpty && !s.isBlank && question.startsWith(s.trim) then return ""
      held.delete(0, upTo)
      s

    /** a round over: its calls of the model's own tools answered and the next round begun, or the turn done */
    private def ended(): String =
      val reply = gen.reply(ask.thinking, ask.tools)
      val (mine, theirs) = reply.toolCalls.partition(c => offered.contains(c.name))
      spent :+= gen.timing
      if mine.isEmpty || round > most then
        val rest = if hidden then reply.content else if mine.isEmpty then held.toString else ""
        held.clear()
        val whole = (shown.toString + rest).trim
        if (helped || round > 0) && !unarmed && theirs.isEmpty && (whole.isEmpty || whole == question) then
          unarmed = true
          said :+= reply.copy(content = "", toolCalls = Vector.empty)
          gen.close()
          val asked = if mine.isEmpty then ask else Abled.told(ask, "", mine, mine.map(_ => Enough))
          ask = asked.copy(tools = asked.tools.filterNot(t => own.exists(_.spec == t)))
          hidden = ask.thinking
          gen = inner.start(ask)
          ""
        else
          over = true
          said :+= reply.copy(toolCalls = theirs)
          rest
      else
        // the client's calls made beside ours wait: the model makes them again once it has read our answers
        said :+= reply.copy(toolCalls = Vector.empty)
        round += 1
        // closed first: an ability may ask this very model, which must be free for it
        gen.close()
        val answers = mine.map { c =>
          if answering > seconds * 1_000_000_000L then round = most + 1
          val key = (c.name, c.arguments)
          if round > most then Enough
          else if answered.contains(key) then { round = most + 1; s"${answered(key)}\n$Again $Enough" }
          else
            val from = System.nanoTime()
            val a = try offered(c.name).answer(c.arguments)
              catch case e: Exception => s"${c.name} failed: ${e.getMessage}"
            answering += System.nanoTime() - from
            answered(key) = a
            a
        }
        ask = Abled.told(ask, reply.content, mine, answers)
        held.clear()
        hidden = ask.thinking
        gen = inner.start(ask)
        if reply.content.isEmpty then "" else "\n\n"

    def text: String = shown.toString
    def byStop: Boolean = gen.byStop
    def close(): Unit = gen.close()
    /** the prompt of the first round, the work of all */
    def timing: Timing =
      val all = if over then spent else spent :+ gen.timing
      Timing(all.head.promptTokens, all.map(_.prefillNanos).sum, all.map(_.tokens).sum, all.map(_.decodeNanos).sum,
        all.head.cachedTokens)
    override def reply(thinking: Boolean, tools: Seq[Json]): Reply =
      def joined(f: Reply => String) = said.map(f).filter(_.nonEmpty).mkString("\n\n")
      if over then Reply(joined(_.reasoning), joined(_.content), said.last.toolCalls)
      else Reply.parse(text, thinking, tools)

  private val Call = "<tool_call>"
  private val Close = "</think>"
  private val Again = "This very call was made before and has the same answer."
  private val Enough = "No more calls in this turn. Answer with what you have, and say what is missing."
  /** how long an end of `s` may begin a call */
  private def tail(s: StringBuilder): Int =
    (math.min(Call.length - 1, s.length) to 1 by -1).find(n => s.endsWith(Call.substring(0, n))).getOrElse(0)

object Abled:
  /** what `before` makes of a user's message */
  enum First:
    /** nothing: the model answers */
    case Pass
    /** the turn's whole answer: the model is not asked */
    case Said(text: String)
    /** a call as if the model had made it, and its answer: the model goes on from there. `all`: the answer has all that
     * is asked, so the model is offered no tools where that is free: told not to compute it again, it still did */
    case Told(call: ToolCall, answer: String, all: Boolean = false)

  /** THE USER'S WORDS, when the turn is the user's: after the last assistant's message there is no tool's result. The
   * client's own additions (Claude Code's `<system-reminder>`, a system message after the user's; codex's
   * `<environment_context>`, its own message before the user's, and the instructions older ones sent so) are
   * not the words */
  def asked(ask: Ask): Option[String] =
    val last = ask.messages.drop(ask.messages.lastIndexWhere(_("role") == Json.Str("assistant")) + 1)
    if last.exists(_("role") == Json.Str("tool")) then None
    else last.filter(_("role") == Json.Str("user")).map(_("content")).collect { case Json.Str(s) =>
      clients.foldLeft(s)((t, tag) => t.replaceAll(s"(?s)<$tag>.*?</$tag>", "")).trim }.find(_.nonEmpty)

  /** the spans a client adds to the user's message, or sends as one of its own */
  private val clients = Vector("system-reminder", "environment_context", "user_instructions", "INSTRUCTIONS")

  private def told(ask: Ask, content: String, calls: Vector[ToolCall], answers: Vector[String]): Ask =
    ask.copy(messages = (ask.messages :+ Json.obj("role" -> Json.Str("assistant"), "content" -> Json.Str(content),
      "tool_calls" -> Json.Arr(calls.map(c => Json.obj("type" -> Json.Str("function"),
        "function" -> Json.obj("name" -> Json.Str(c.name), "arguments" -> c.arguments)))))) ++
      answers.map(a => Json.obj("role" -> Json.Str("tool"), "content" -> Json.Str(a))))

  private def said(answer: String): Llm.Generation = new Llm.Generation:
    private var left = Option(answer)
    def next() = { val piece = left; left = None; piece }
    def text = answer
    def timing = Timing(0, 1, 0, 1)
    def byStop = true
    def close() = ()
    override def reply(thinking: Boolean, tools: Seq[Json]) = Reply("", answer, Vector.empty)
