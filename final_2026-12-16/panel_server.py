"""Start this panel with a local workaround for Streamlit 1.62.0."""
from starlette.websockets import WebSocket, WebSocketDisconnect, WebSocketState

_original_receive = WebSocket.receive_bytes


async def receive_panel_bytes(socket):
    # Streamlit treats every RuntimeError here as a text frame and calls
    # close() again. Use its normal disconnect path only for closed sockets.
    if socket.application_state is WebSocketState.DISCONNECTED:
        raise WebSocketDisconnect(code=1006)
    return await _original_receive(socket)


if __name__ == "__main__":
    import streamlit
    from streamlit.web.cli import main

    if streamlit.__version__ == "1.62.0":
        WebSocket.receive_bytes = receive_panel_bytes
    main()
