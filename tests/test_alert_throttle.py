"""
Tests for the AlertThrottle rate limiter.

The throttle keeps a camera pointed at an unknown/spoofed face from
flooding the alert log (and SMTP) on every processed frame.
"""
from __future__ import annotations

from app.services.alert_service import AlertThrottle


class TestAlertThrottle:
    def test_first_send_is_allowed(self):
        throttle = AlertThrottle(cooldown_seconds=60)
        assert throttle.should_send(("UNKNOWN_FACE", "cam-1")) is True

    def test_repeat_within_cooldown_is_suppressed(self):
        throttle = AlertThrottle(cooldown_seconds=60)
        key = ("UNKNOWN_FACE", "cam-1")
        assert throttle.should_send(key) is True
        assert throttle.should_send(key) is False
        assert throttle.should_send(key) is False

    def test_different_keys_are_independent(self):
        throttle = AlertThrottle(cooldown_seconds=60)
        assert throttle.should_send(("UNKNOWN_FACE", "cam-1")) is True
        assert throttle.should_send(("UNKNOWN_FACE", "cam-2")) is True
        assert throttle.should_send(("SPOOF_ATTEMPT", "cam-1")) is True

    def test_zero_cooldown_always_allows(self):
        throttle = AlertThrottle(cooldown_seconds=0)
        key = ("UNKNOWN_FACE", "cam-1")
        assert throttle.should_send(key) is True
        assert throttle.should_send(key) is True

    def test_reset_reenables_key(self):
        throttle = AlertThrottle(cooldown_seconds=60)
        key = ("UNKNOWN_FACE", "cam-1")
        throttle.should_send(key)
        assert throttle.should_send(key) is False
        throttle.reset(key)
        assert throttle.should_send(key) is True

    def test_reset_all_clears_everything(self):
        throttle = AlertThrottle(cooldown_seconds=60)
        throttle.should_send(("A",))
        throttle.should_send(("B",))
        throttle.reset()
        assert throttle.should_send(("A",)) is True
        assert throttle.should_send(("B",)) is True
