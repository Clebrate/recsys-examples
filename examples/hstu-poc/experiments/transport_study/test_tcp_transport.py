"""CPU-only TCP framing, coverage, persistence and error propagation checks."""
import threading
import unittest

from tcp_transport import TcpClient, TcpServer, _plan


class TcpTransportTest(unittest.TestCase):
    def test_plans_above_four_gibibytes_preserve_full_width_ranges(self):
        # Plan integer offsets only: no multi-GiB payload buffer is allocated.
        remote, local, size = (1 << 34) + 11, (1 << 35) + 19, (1 << 32) + 37
        for streams in (1, 4):
            with self.subTest(streams=streams):
                plans = _plan([[(remote, local, size)]], streams,
                              local_bytes=local + size, remote_bytes=remote + size)
                pieces = sorted((piece for stream in plans for piece in stream[0]),
                                key=lambda piece: piece[1])
                cursor = local
                for r, l, n in pieces:
                    self.assertEqual(l, cursor)
                    self.assertEqual(r, remote + (cursor - local))
                    self.assertGreater(n, 0)
                    cursor += n
                self.assertEqual(cursor, local + size)
                self.assertEqual(sum(piece[2] for piece in pieces), size)
                self.assertGreater(pieces[-1][0], 1 << 32)
                self.assertGreater(pieces[-1][1], 1 << 32)
                if streams == 1:
                    self.assertGreater(pieces[0][2], 1 << 32)

    def _server(self, source, streams):
        server = TcpServer(source, "127.0.0.1", 0, streams=streams, timeout=3,
                           buffer_bytes=16384, chunk_bytes=97)
        errors = []

        def serve():
            try:
                server.serve_until_shutdown()
            except Exception as error:
                errors.append(error)

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        return server, thread, errors

    def test_one_and_four_streams_multiple_layers_and_sequences(self):
        for streams in (1, 4):
            with self.subTest(streams=streams):
                source = bytearray((i * 17 + 5) % 256 for i in range(10000))
                destination = bytearray([222] * 12000)
                layers = [[(3, 7, 301), (800, 1000, 17)],
                          [(2048, 2500, 4097)], [], [(7001, 9000, 411)]]
                server, thread, errors = self._server(source, streams)
                client = TcpClient(destination, "127.0.0.1", server.address[1],
                                   streams=streams, timeout=3, chunk_bytes=83)
                try:
                    client.configure(layers)
                    addresses = client.metadata()["connections"]
                    for seq in (11, 12):
                        source[:] = bytes((i * 19 + seq) % 256 for i in range(len(source)))
                        destination[:] = bytes([222]) * len(destination)
                        callbacks = []

                        def layer_ready(layer):
                            for remote, local, size in layers[layer]:
                                self.assertEqual(destination[local:local+size],
                                                 source[remote:remote+size])
                            callbacks.append(layer)

                        client.start(seq, callback=layer_ready)
                        client.wait(timeout=3)
                        expected = bytearray([222] * len(destination))
                        for layer in layers:
                            for remote, local, size in layer:
                                expected[local:local+size] = source[remote:remote+size]
                        self.assertEqual(destination, expected)
                        self.assertEqual(callbacks, list(range(len(layers))))
                        self.assertEqual(client.metadata()["connections"], addresses)
                    self.assertEqual(len(addresses), streams)
                finally:
                    client.close()
                    thread.join(timeout=4)
                    server.close()
                self.assertFalse(thread.is_alive())
                self.assertEqual(errors, [])

    def test_reconfigure_outside_requests(self):
        source = bytearray(range(200))
        destination = bytearray(200)
        server, thread, errors = self._server(source, 4)
        client = TcpClient(destination, "127.0.0.1", server.address[1], streams=4, timeout=3)
        try:
            for seq, layers in enumerate(([[(0, 0, 17)]], [[(50, 30, 100)], [(7, 0, 3)]])):
                client.configure(layers)
                client.start(seq)
                client.wait(timeout=3)
                for layer in layers:
                    for remote, local, size in layer:
                        self.assertEqual(destination[local:local+size], source[remote:remote+size])
        finally:
            client.close()
            thread.join(timeout=4)
            server.close()
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])

    def test_callback_failure_is_propagated_without_deadlock(self):
        server, thread, errors = self._server(bytearray(10000), 4)
        client = TcpClient(bytearray(10000), "127.0.0.1", server.address[1], streams=4, timeout=3)
        try:
            client.configure([[(0, 0, 4096)], [(4096, 4096, 4096)]])

            def failed(_layer):
                raise ValueError("intentional callback failure")

            client.start(1, callback=failed)
            with self.assertRaisesRegex(RuntimeError, "receive worker failed"):
                client.wait(timeout=3)
        finally:
            client.close()
            thread.join(timeout=4)
            server.close()
        self.assertFalse(thread.is_alive())
        self.assertTrue(errors)

    def test_server_rejects_out_of_range_source_without_hanging(self):
        server, thread, errors = self._server(bytearray(10), 1)
        client = TcpClient(bytearray(100), "127.0.0.1", server.address[1], timeout=3)
        try:
            with self.assertRaisesRegex(ValueError, "exceeds the remote"):
                client.configure([[(7, 0, 10)]])
        finally:
            client.close()
            thread.join(timeout=4)
            server.close()
        self.assertFalse(thread.is_alive())
        self.assertTrue(errors)


if __name__ == "__main__":
    unittest.main()
