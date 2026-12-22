import unittest
from unittest.mock import AsyncMock, Mock, patch

from starlette.websockets import WebSocket
from streamlit.web.server.starlette.starlette_websocket import create_websocket_handler
from panel_server import receive_panel_bytes


class PanelServerTest(unittest.IsolatedAsyncioTestCase):
    async def test_close_after_accept_cleans_up_once(self):
        send = AsyncMock()
        receive = AsyncMock(return_value={"type": "websocket.connect"})
        socket = WebSocket({"type":"websocket","headers":[(b"host",b"localhost"),
                            (b"origin",b"http://localhost")]}, receive, send)
        original_accept = socket.accept

        async def accept_then_close(**kwargs):
            await original_accept(**kwargs)
            await socket.close()

        socket.accept = accept_then_close
        runtime = Mock()
        runtime.connect_session.return_value = "test"
        with patch.object(WebSocket, "receive_bytes", receive_panel_bytes):
            await create_websocket_handler(runtime)(socket)
        self.assertEqual([c.args[0]["type"] for c in send.await_args_list],
                         ["websocket.accept", "websocket.close"])
        runtime.disconnect_session.assert_called_once()

    async def test_binary_and_unaccepted_connections(self):
        receive = AsyncMock(side_effect=[{"type":"websocket.connect"},
                            {"type":"websocket.receive","bytes":b"test"}])
        socket = WebSocket({"type":"websocket"},receive,AsyncMock())
        with self.assertRaises(RuntimeError):
            await receive_panel_bytes(socket)
        await socket.accept()
        self.assertEqual(await receive_panel_bytes(socket), b"test")
