from dataclasses import dataclass
from typing import Optional, Protocol
import time

class OutputBackend(Protocol):
    def send(self, state: str) -> None: ...

class ConsoleBackend:
    def send(self, state: str) -> None:
        print(f"[SWITCH] {state}")

@dataclass
class SwitchController:
    backend: OutputBackend
    stable_required_frames: int = 5
    last_gesture: Optional[str] = None
    stable_count: int = 0
    state: str = "OFF"  # Logical switch state
    last_change_time: float = time.time()

    def update_gesture(self, gesture: Optional[str]) -> Optional[str]:
        """Update with current frame gesture ("OPEN" or "CLOSED").
        If gesture is None (no hand), ignore and keep current state.
        Returns new state if changed else None.
        """
        if gesture is None:
            # Lost hand: reset stability so next detection must be stable again
            self.last_gesture = None
            self.stable_count = 0
            return None

        if gesture == self.last_gesture:
            self.stable_count += 1
        else:
            self.last_gesture = gesture
            self.stable_count = 1

        if self.stable_count >= self.stable_required_frames:
            desired_state = "ON" if gesture == "CLOSED" else "OFF"
            if desired_state != self.state:
                self.state = desired_state
                self.last_change_time = time.time()
                self.backend.send(self.state)
                return self.state
        return None
