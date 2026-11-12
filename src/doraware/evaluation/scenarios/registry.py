"""Scenario sources, selected by ``evaluation.scenario_source``.

A scenario source turns scenario ids into :class:`ScenarioBundle` objects and
names suites of ids. A factory is ``(params) -> ScenarioSource`` with
``params`` = ``evaluation.<source>`` (``{}`` if absent). Built-in sources live
in ``evaluation/scenarios/``; separately installed packages register under the
``doraware.scenario_sources`` entry-point group.
"""
from __future__ import annotations

from typing import Any, Dict, List, Protocol

from doraware.core.registry import Registry
from doraware.evaluation.scenarios.bundle import ScenarioBundle


class ScenarioSource(Protocol):
    def suite(self, name: str, n_random: int = 0) -> List[str]:
        """Scenario ids of a named suite (``n_random`` adds that many seeded random scenes)."""

    def build(self, scenario_id: str, seed: int, cfg: Dict[str, Any]) -> ScenarioBundle:
        """The bundle of one scenario; ``cfg`` is the full system config."""


SOURCES: Registry[ScenarioSource] = Registry("scenario source", "doraware.scenario_sources")


@SOURCES.register("parking")
def _parking(params: Dict[str, Any]) -> ScenarioSource:
    from doraware.evaluation.scenarios.parking import ParkingScenarios
    return ParkingScenarios()


@SOURCES.register("road")
def _road(params: Dict[str, Any]) -> ScenarioSource:
    from doraware.evaluation.scenarios.road import RoadScenarios
    return RoadScenarios()


@SOURCES.register("city")
def _city(params: Dict[str, Any]) -> ScenarioSource:
    from doraware.evaluation.scenarios.city import CityScenarios
    return CityScenarios()


@SOURCES.register("town")
def _town(params: Dict[str, Any]) -> ScenarioSource:
    from doraware.evaluation.scenarios.town import TownScenarios
    return TownScenarios()


@SOURCES.register("routes")
def _routes(params: Dict[str, Any]) -> ScenarioSource:
    from doraware.evaluation.scenarios.town import TownScenarios
    return TownScenarios(params.get("world", "town"))


@SOURCES.register("town_parking")
def _town_parking(params: Dict[str, Any]) -> ScenarioSource:
    from doraware.evaluation.scenarios.town_parking import TownParkingScenarios
    return TownParkingScenarios()


def make_scenario_source(cfg: Dict[str, Any]) -> ScenarioSource:
    return SOURCES.create_from_section(cfg["evaluation"], key="scenario_source")
