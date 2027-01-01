package okay.llm

import okay.scala3.*

/** several answers to one ask: written in turns, not one after another */
class TogetherSuite extends munit.FunSuite:
  /** the i-th generation started writes `lengths(i)` pieces; who was asked for a piece, and closed, in order */
  private final class Turns(lengths: Vector[Int]) extends Llm.Backend:
    val log = scala.collection.mutable.ArrayBuffer.empty[String]
    private var started = 0
    def name = "turns"
    def count(ask: Ask): Int = 1
    def start(ask: Ask): Llm.Generation =
      val i = started
      started += 1
      new Llm.Generation:
        private var made = 0
        def next(): Option[String] =
          if log.size < 20 then log += s"$i"
          if made == lengths(i) then None else { made += 1; Some(s"$i") }
        def text: String = s"$i" * made
        def timing: Timing = Timing(1, 1L, made, 1L, 0)
        def byStop: Boolean = true
        def close(): Unit = if log.size < 20 then log += s"end $i"

  private def texts(b: Llm.Backend, n: Int): Vector[String] =
    run(Llm.on(b)(Llm.completeMany[Llm](Programs.user("hi"), n))).map(_.reply.content)

  test("a piece of each in turn, one finished closed at once, the answers in the order started"):
    val b = Turns(Vector(3, 1, 2))
    assertEquals(texts(b, 3), Vector("000", "1", "22"))
    assertEquals(b.log.toVector, Vector("0", "1", "2", "0", "1", "end 1", "2", "0", "2", "end 2", "0", "end 0"))

  test("long answers: no stack grows with them"):
    assertEquals(texts(Turns(Vector(200000, 100000)), 2).map(_.length), Vector(200000, 100000))
