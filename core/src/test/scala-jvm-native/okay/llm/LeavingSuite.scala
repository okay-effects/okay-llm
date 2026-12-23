package okay.llm

import java.net.Socket
import java.util.concurrent.{CountDownLatch, TimeUnit}
import java.util.concurrent.atomic.AtomicInteger

/** a client that leaves before its answer is told of at once; one that waits gets its answer, and is never told of */
class LeavingSuite extends munit.FunSuite:
  private def serving(f: (Request, java.io.OutputStream, Server.Leaving) => Unit): Int =
    val port = { val s = java.net.ServerSocket(0); val p = s.getLocalPort; s.close(); p }
    val t = Thread(() => Server.watched(port)(f))
    t.setDaemon(true); t.start()
    port

  private def ask(port: Int): Socket =
    def open(tries: Int): Socket =
      try Socket("127.0.0.1", port)
      catch case e: java.io.IOException => if tries == 0 then throw e else { Thread.sleep(50); open(tries - 1) }
    val s = open(100)
    s.getOutputStream.write("POST /x HTTP/1.1\r\nContent-Length: 2\r\n\r\nhi".getBytes("UTF-8"))
    s.getOutputStream.flush()
    s

  test("a client gone while nothing is written"):
    val gone = CountDownLatch(1)
    val served = CountDownLatch(1)
    val port = serving { (_, _, leaving) =>
      leaving.onGone(() => gone.countDown())
      served.countDown()
      gone.await(10, TimeUnit.SECONDS)
    }
    val s = ask(port)
    assert(served.await(10, TimeUnit.SECONDS))
    val t = System.nanoTime()
    s.close()
    assert(gone.await(10, TimeUnit.SECONDS), "not told")
    assert(System.nanoTime() - t < 2_000_000_000L)

  test("clients that wait past the watch's look get their answers, the end at once, and none is said to be gone"):
    val gone = AtomicInteger(0)
    val port = serving { (r, out, leaving) =>
      leaving.onGone(() => gone.incrementAndGet())
      Thread.sleep(700)
      out.write(s"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n${r.body}".getBytes("UTF-8"))
    }
    for _ <- 1 to 3 do
      val all = (1 to 8).map(_ => ask(port))
      val t = System.nanoTime()
      for s <- all do
        assert(String(s.getInputStream.readAllBytes(), "UTF-8").endsWith("\r\n\r\nhi"))
        s.close()
      assert(System.nanoTime() - t < 1_500_000_000L, s"${(System.nanoTime() - t) / 1000000} ms")
    Thread.sleep(700)
    assertEquals(gone.get, 0)
