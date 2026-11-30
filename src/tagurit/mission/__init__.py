"""
Mission control for the live demo: an emulated radio link, a resettable mission runner, and its log.

``link`` is a TCP relay that stands in for the scout's radio and
``profiles`` decides when it is up, down or slow. ``query`` carries a query
change from the cloudlet to the scout over that link. ``catalogue`` reads
the missions on disk, ``runner`` flies one at a time through
``tagurit.orchestrator`` and watches it, and ``debrief`` computes what the
run amounted to, against the ``baseline`` of sending in capture order.
``vitals`` samples the scout's power, memory and GPU load on a Jetson.
``server`` serves the page in ``static`` (it alone needs the ``demo``
extra), ``cloudlet`` starts the laptop's side, and ``sweep`` is a
standalone measurement of flow control under uplink caps. This package
drives the system and is no part of it: nothing outside ``mission``
imports it.
"""
