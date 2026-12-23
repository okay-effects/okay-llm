package okay.llm

import okay.effects.json.Json

import java.io.{BufferedInputStream, InputStream, OutputStream}
import java.net.{InetAddress, ServerSocket}

/** THE SERVER: HTTP/1.1 on a socket (the JVM's and Scala Native's java.net alike) — a connection a request, each on a
 * thread of its own, to the program `serve` makes of it. Requests are served at once: a backend serializes what must
 * be (okay-mlx: one MLX thread, the generations taking turns a token at a time), so a short request does not wait
 * for a long one to end */
object Server:
  def run(port: Int, host: String = "127.0.0.1")(serve: (Request, OutputStream) => Unit): Unit =
    watched(port, host)((req, out, _) => serve(req, out))

  /** `run`, told when a client leaves before its answer: a long one is work for nobody, and a write that fails tells of
   * it late, or never when nothing is written until the end */
  def watched(port: Int, host: String = "127.0.0.1")(serve: (Request, OutputStream, Leaving) => Unit): Unit =
    // the address reused: a server restarted at once binds the port its predecessor's closed sockets still hold
    val server = ServerSocket()
    server.setReuseAddress(true)
    server.bind(java.net.InetSocketAddress(InetAddress.getByName(host), port), 64)
    System.err.println(s"listening on http://$host:$port")
    while true do
      val socket = server.accept()
      val t = Thread(() => connection(socket, serve), s"http-${socket.getPort}")
      t.setDaemon(true)
      t.start()

  private def connection(socket: java.net.Socket, serve: (Request, OutputStream, Leaving) => Unit): Unit =
    var leaving = Option.empty[Leaving]
    try
      val in = BufferedInputStream(socket.getInputStream)
      val out = socket.getOutputStream
      read(in).foreach { req =>
        val l = Leaving(socket, in)
        leaving = Some(l)
        try serve(req, out, l)
        catch case e: Throwable =>
          System.err.println(s"${req.method} ${req.path}: $e")
          // where it was thrown: the first frames (an `ArrayIndexOutOfBoundsException` alone says nothing)
          e.getStackTrace.take(8).foreach(f => System.err.println(s"    at $f"))
          val body = s"""{"error":{"type":"api_error","message":${Json.quote(e.toString)}}}"""
          try out.write((s"HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\n" +
            s"Content-Length: ${body.getBytes("UTF-8").length}\r\nConnection: close\r\n\r\n$body").getBytes("UTF-8"))
          catch case _: java.io.IOException => ()
      }
    catch case e: java.io.IOException => System.err.println(s"connection: $e")
    finally
      leaving.foreach(_.end())
      socket.close()

  /** A CLIENT WATCHED while it is served. It has nothing more to send (each answer closes its connection), so the end of
   * its stream is its leaving: a client that shuts down its sending half and still reads is taken for gone too */
  final class Leaving private[Server] (socket: java.net.Socket, in: InputStream):
    @volatile private var over = false
    private var watch = Option.empty[Thread]

    /** `f` once, on a thread of its own, if the client leaves while it is served */
    def onGone(f: () => Unit): Unit = if watch.isEmpty then
      socket.setSoTimeout(Leaving.look)
      val t = Thread(() => if gone() && !over then f(), "http-leaving")
      t.setDaemon(true)
      watch = Some(t)
      t.start()

    @annotation.tailrec private def gone(): Boolean =
      val c = if over then 0 else
        try in.read()
        catch
          case _: java.net.SocketTimeoutException => -2
          case _: java.io.IOException => -1
      if c == -2 then gone() else c == -1

    /** the answer is out: the client is told so at once, and nothing reads the socket when it is closed (its number may
     * be another connection's then) */
    private[Server] def end(): Unit =
      over = true
      watch.foreach { t =>
        try { socket.shutdownOutput(); socket.shutdownInput() } catch case _: java.io.IOException => ()
        t.join()
      }

  private object Leaving:
    /** a read of the watched socket waits this long at most (ms), then looks whether the answer is out */
    val look = 500

  /** a request: its line, headers, and body — by Content-Length, or chunked */
  def read(in: InputStream): Option[Request] =
    val first = line(in)
    if first.isEmpty then return None
    val Array(method, path, _*) = first.split(' '): @unchecked
    val headers = Iterator.continually(line(in)).takeWhile(_.nonEmpty).flatMap { h =>
      val i = h.indexOf(':')
      if i < 0 then None else Some(h.substring(0, i).trim.toLowerCase -> h.substring(i + 1).trim)
    }.toMap
    val body =
      if headers.get("transfer-encoding").exists(_.toLowerCase.contains("chunked")) then
        val b = java.io.ByteArrayOutputStream()
        var size = Integer.parseInt(line(in).takeWhile(_ != ';').trim, 16)
        while size > 0 do
          b.write(in.readNBytes(size))
          line(in)
          size = Integer.parseInt(line(in).takeWhile(_ != ';').trim, 16)
        b.toByteArray
      else in.readNBytes(headers.get("content-length").map(_.toInt).getOrElse(0))
    Some(Request(method, path, headers, String(body, "UTF-8")))

  /** a line to CRLF (or LF), without it */
  private def line(in: InputStream): String =
    val b = java.io.ByteArrayOutputStream()
    var c = in.read()
    while c >= 0 && c != '\n' do
      if c != '\r' then b.write(c)
      c = in.read()
    String(b.toByteArray, "UTF-8")
