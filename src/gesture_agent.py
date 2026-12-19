"""Gesture control sub-agent for Beru - manages hand gesture tracking as a LiveKit agent."""

import logging
import textwrap

from dotenv import load_dotenv
from livekit.agents import Agent, function_tool
from livekit.agents.llm import ToolError
from livekit.plugins import google

from gesture_controller import gesture_controller

logger = logging.getLogger("agent")

load_dotenv(".env.local")

_GESTURE_INSTRUCTIONS = textwrap.dedent(
    """\
    You are Beru's Gesture Control Assistant. You manage hand gesture tracking
    that lets sir control the mouse cursor with bare hand movements through the webcam.

    # Available Capabilities
    - start_gesture_control: Start hand tracking with optional overlay window
    - stop_gesture_control: Stop hand tracking
    - set_gesture_sensitivity: Adjust cursor movement sensitivity
    - get_gesture_status: Check if gesture control is active
    - return_to_beru: Hand control back to Beru

    # Gesture Reference (inform sir when asked)
    - Index finger pointing: Move mouse cursor
    - Pinch (thumb + index close): Click / drag (hold pinch and move to drag)
    - Two fingers up (index + middle) + move: Scroll up/down
    - Open palm (5 fingers): Idle / no action
    - Fist (0 fingers): Right click
    - Press 'Q' on keyboard while overlay is visible to stop

    # Spoken Voice Rules
    - Keep replies concise: 1 to 3 spoken sentences.
    - Describe actions naturally as a professional personal assistant.
    """
)


class GestureAgent(Agent):
    """Sub-agent for managing hand gesture control."""

    def __init__(self, chat_ctx=None, initial_request: str | None = None) -> None:
        super().__init__(
            instructions=_GESTURE_INSTRUCTIONS,
            llm=google.LLM(model="gemini-2.5-flash"),
            **({"chat_ctx": chat_ctx} if chat_ctx is not None else {}),
        )
        self._initial_request = initial_request

    async def on_enter(self) -> None:
        if self._initial_request:
            await self.session.say(
                static_text=f"Activating gesture control now, sir. {self._initial_request}"
            )
        else:
            await self.session.say(
                static_text="Gesture control ready, sir. Would you like me to start hand tracking?"
            )

    @function_tool
    async def start_gesture_control(self, show_overlay: bool = True):
        """Start hand gesture tracking using the webcam. This lets you control the mouse with hand movements.

        Args:
            show_overlay: Whether to show a video window with hand landmarks drawn. Defaults to True.
        """
        if gesture_controller.is_running:
            return "Gesture control is already active."

        try:
            gesture_controller.start(show_overlay=show_overlay)
            overlay_msg = (
                "with visual overlay" if show_overlay else "running in background"
            )
            return (
                f"Gesture control started {overlay_msg}.\n\n"
                "Gestures available:\n"
                "- Point index finger: move cursor\n"
                "- Pinch (thumb + index): click or drag\n"
                "- Two fingers (index + middle): scroll\n"
                "- Open palm: idle\n"
                "- Fist: right click\n"
                "- Press 'Q' to stop (if overlay visible)"
            )
        except Exception as e:
            raise ToolError(f"Failed to start gesture control: {e}") from e

    @function_tool
    async def stop_gesture_control(self):
        """Stop hand gesture tracking and release the webcam."""
        if not gesture_controller.is_running:
            return "Gesture control is not currently active."

        try:
            gesture_controller.stop()
            return "Gesture control stopped. Mouse control returned to normal."
        except Exception as e:
            raise ToolError(f"Failed to stop gesture control: {e}") from e

    @function_tool
    async def set_gesture_sensitivity(self, sensitivity: float = 1.0):
        """Adjust the cursor movement sensitivity for gesture control.

        Args:
            sensitivity: Sensitivity multiplier. 1.0 is default. Higher values make cursor move faster, lower values make it more precise. Range: 0.1 to 3.0.
        """
        gesture_controller.sensitivity = sensitivity
        return f"Gesture sensitivity set to {gesture_controller.sensitivity:.1f}x."

    @function_tool
    async def get_gesture_status(self):
        """Check whether gesture control is currently active."""
        if gesture_controller.is_running:
            return (
                f"Gesture control is ACTIVE.\n"
                f"Sensitivity: {gesture_controller.sensitivity:.1f}x"
            )
        return "Gesture control is NOT active."

    @function_tool
    async def return_to_beru(self, summary: str):
        """Hand voice control back to Beru when gesture control tasks are done.

        Args:
            summary: Brief summary of what was done with gesture control.
        """
        # Stop gesture control if still running
        if gesture_controller.is_running:
            gesture_controller.stop()

        from agent import Assistant

        return (
            Assistant(chat_ctx=self.chat_ctx.copy(exclude_instructions=True)),
            f"Gesture control session complete: {summary}",
        )
