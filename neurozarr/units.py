"""Units for conditions: ``channel.data.rms > 80 * uV``, ``recording.data.duration > 5 * min``.

A value with a unit is converted to the field's own unit before comparing, and a unit
of the wrong kind (``rms > 5 * s``) is an error. A bare number is in the field's own
unit (volts, hertz, seconds; years for ``subject.age``).
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Quantity:
	"""A number with a unit: ``si`` in the SI unit of ``dim`` (V, Hz, s)."""

	si: float
	dim: str

	def __repr__(self) -> str:
		return f"{self.si:g} {self.dim}"


@dataclass(frozen=True)
class Unit(Quantity):
	"""One of a unit: multiply a number by it (``80 * uV``)."""

	name: str = ""

	def __rmul__(self, number: float) -> Quantity:
		return Quantity(float(number) * self.si, self.dim)

	__mul__ = __rmul__

	def __repr__(self) -> str:
		return self.name


V, mV, uV, nV = Unit(1.0, "V", "V"), Unit(1e-3, "V", "mV"), Unit(1e-6, "V", "uV"), Unit(1e-9, "V", "nV")
Hz, kHz = Unit(1.0, "Hz", "Hz"), Unit(1e3, "Hz", "kHz")
s, ms = Unit(1.0, "s", "s"), Unit(1e-3, "s", "ms")
min, h, day, week = Unit(60.0, "s", "min"), Unit(3600.0, "s", "h"), Unit(86400.0, "s", "day"), Unit(604800.0, "s", "week")
year = Unit(31556952.0, "s", "year")  # the mean Gregorian year
month = Unit(year.si / 12, "s", "month")

UNITS: dict[str, Unit] = {u.name: u for u in (V, mV, uV, nV, Hz, kHz, s, ms, min, h, day, week, month, year)}
