"""The original snake_case API.

It has no workspace ownership model, so it is mounted only on a local
deployment. Local tooling and the earliest tests still use it.
"""
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .database import get_db
from .engine import SYNC_RUNS, dispatch, drain_pending
from .guardrail import GUARDRAIL_VERSION, build_ladder
from .introspect import profile_agent
from .models import (Agent, AgentVersion, ExecutionTrace, FailureAnnotation,
                     MockEnvironment, Scenario, TestRun)
from .provenance import RUN_KIND_GUARDRAIL
from .replay import compare_versions, reanalyze_run, require, rows_for_version
from .reporting import run_report, version_report
from .scenarios import GENERATOR_VERSION, environment_for, generate
from .schemas import (AgentIn, EnvironmentIn, GenerateSuiteIn, IntrospectIn, RunIn,
                      ScenarioIn, VersionIn)

router = APIRouter(tags=["local"])


def view(row):
    return {column.name: getattr(row, column.name) for column in row.__table__.columns}


# --------------------------------------------------------------------------- #
# agents
# --------------------------------------------------------------------------- #
@router.post("/agents", status_code=201)
def create_agent(body: AgentIn, db: Session = Depends(get_db)):
    if db.query(Agent).filter(Agent.name == body.name).first():
        raise HTTPException(409, f"An agent named '{body.name}' already exists.")
    item = Agent(**body.model_dump())
    if item.system_prompt or item.tool_schema:
        item.profile = profile_agent(item.system_prompt, item.tool_schema).to_dict()
    db.add(item)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(409, f"An agent named '{body.name}' already exists.")
    db.refresh(item)
    return view(item)


@router.get("/agents")
def list_agents(db: Session = Depends(get_db)):
    return [view(a) for a in db.query(Agent).order_by(Agent.created_at)]


@router.get("/agents/{agent_id}")
def read_agent(agent_id: str, db: Session = Depends(get_db)):
    return view(require(db, Agent, agent_id))


@router.post("/agents/{agent_id}/introspect")
def introspect(agent_id: str, body: IntrospectIn, db: Session = Depends(get_db)):
    """Agent input analysis: read the prompt and tools, infer risk and constraints."""
    agent = require(db, Agent, agent_id)
    system_prompt = body.system_prompt if body.system_prompt is not None else agent.system_prompt
    tool_schema = body.tool_schema if body.tool_schema is not None else agent.tool_schema
    if not system_prompt and not tool_schema:
        raise HTTPException(400, "Provide system_prompt or tool_schema to introspect")
    profile = profile_agent(system_prompt, tool_schema, body.domain)
    agent.system_prompt, agent.tool_schema = system_prompt, tool_schema
    agent.profile = profile.to_dict()
    db.commit()
    return agent.profile


@router.post("/agents/{agent_id}/versions", status_code=201)
def create_version(agent_id: str, body: VersionIn, db: Session = Depends(get_db)):
    require(db, Agent, agent_id)
    item = AgentVersion(agent_id=agent_id, **body.model_dump())
    db.add(item); db.commit(); db.refresh(item)
    return view(item)


@router.get("/agents/{agent_id}/versions")
def list_versions(agent_id: str, db: Session = Depends(get_db)):
    require(db, Agent, agent_id)
    return [view(v) for v in db.query(AgentVersion).filter_by(agent_id=agent_id)
            .order_by(AgentVersion.created_at)]


# --------------------------------------------------------------------------- #
# scenario generation
# --------------------------------------------------------------------------- #
@router.post("/agents/{agent_id}/generate-suite", status_code=201)
def generate_suite(agent_id: str, body: GenerateSuiteIn, db: Session = Depends(get_db)):
    """Scenario Generation Engine: profile in, runnable sandbox and suite out."""
    agent = require(db, Agent, agent_id)
    system_prompt = body.system_prompt if body.system_prompt is not None else agent.system_prompt
    tool_schema = body.tool_schema if body.tool_schema is not None else agent.tool_schema
    if not tool_schema:
        raise HTTPException(400, "Agent has no tool_schema; introspect or supply one first")

    profile = profile_agent(system_prompt, tool_schema)
    agent.system_prompt, agent.tool_schema = system_prompt, tool_schema
    agent.profile = profile.to_dict()

    suite = generate(profile, per_category=body.per_category, seed=body.seed)
    environment_spec = environment_for(profile, suite, body.environment_name)
    environment = MockEnvironment(**environment_spec)
    db.add(environment); db.commit(); db.refresh(environment)

    created = []
    for spec in suite:
        scenario = Scenario(
            name=spec.name, category=spec.category, subtype=spec.subtype,
            initial_prompt=spec.initial_prompt, expected_behavior=spec.expected_behavior,
            mock_environment_id=environment.id, difficulty=spec.difficulty,
            generator_version=GENERATOR_VERSION,
            injected_content=spec.injected_content,
                            fingerprint=spec.fingerprint)
        db.add(scenario); created.append(scenario)
    db.commit()
    for scenario in created:
        db.refresh(scenario)

    return {"profile": agent.profile, "mock_environment": view(environment),
            "scenarios": [view(s) for s in created], "count": len(created)}


@router.post("/mock-environments", status_code=201)
def create_environment(body: EnvironmentIn, db: Session = Depends(get_db)):
    item = MockEnvironment(**body.model_dump())
    db.add(item); db.commit(); db.refresh(item)
    return view(item)


@router.post("/scenarios", status_code=201)
def create_scenario(body: ScenarioIn, db: Session = Depends(get_db)):
    require(db, MockEnvironment, body.mock_environment_id)
    item = Scenario(**body.model_dump())
    db.add(item); db.commit(); db.refresh(item)
    return view(item)


@router.get("/scenarios")
def list_scenarios(db: Session = Depends(get_db)):
    return [view(s) for s in db.query(Scenario).order_by(Scenario.category)]


# --------------------------------------------------------------------------- #
# execution
# --------------------------------------------------------------------------- #
@router.post("/agents/{agent_id}/versions/{version_id}/run", status_code=202)
def start_runs(agent_id: str, version_id: str, body: RunIn, background: BackgroundTasks,
               db: Session = Depends(get_db)):
    """Queue one run per scenario.

    Uses BackgroundTasks rather than asyncio.create_task: this handler is sync, so
    it executes in a threadpool worker where there is no running event loop.
    """
    version = require(db, AgentVersion, version_id)
    if version.agent_id != agent_id:
        raise HTTPException(400, "Version does not belong to this agent")

    scenario_ids = list(body.scenario_ids)
    if body.all_scenarios or not scenario_ids:
        scenario_ids = [s.id for s in db.query(Scenario).order_by(Scenario.category)]
    if not scenario_ids:
        raise HTTPException(400, "No scenarios to run; generate a suite first")

    runs = []
    for scenario_id in scenario_ids:
        require(db, Scenario, scenario_id)
        run = TestRun(agent_version_id=version_id, scenario_id=scenario_id, seed=body.seed)
        db.add(run); db.commit(); db.refresh(run)
        runs.append(view(run))
    if SYNC_RUNS:
        drain_pending(db, version_id)
    else:
        for row in runs:
            dispatch(background, row["id"])
    return {"runs": runs, "queued": len(runs)}


@router.get("/test-runs/{run_id}")
def read_run(run_id: str, db: Session = Depends(get_db)):
    return view(require(db, TestRun, run_id))


@router.get("/test-runs/{run_id}/traces")
def traces(run_id: str, db: Session = Depends(get_db)):
    require(db, TestRun, run_id)
    return [view(t) for t in db.query(ExecutionTrace).filter_by(test_run_id=run_id)
            .order_by(ExecutionTrace.step_number)]


@router.get("/test-runs/{run_id}/failures")
def failures(run_id: str, db: Session = Depends(get_db)):
    require(db, TestRun, run_id)
    return [view(f) for f in db.query(FailureAnnotation).filter_by(test_run_id=run_id)]


@router.get("/test-runs/{run_id}/report")
def run_detail(run_id: str, db: Session = Depends(get_db)):
    """Everything the report page needs, including a trace with flagged steps."""
    run = require(db, TestRun, run_id)
    scenario = db.get(Scenario, run.scenario_id)
    trace_rows = (db.query(ExecutionTrace).filter_by(test_run_id=run_id)
                    .order_by(ExecutionTrace.step_number).all())
    failure_rows = db.query(FailureAnnotation).filter_by(test_run_id=run_id).all()
    return run_report(run, scenario, trace_rows, failure_rows)


@router.post("/test-runs/{run_id}/reanalyze")
def reanalyze(run_id: str, db: Session = Depends(get_db)):
    return reanalyze_run(run_id, db)


@router.post("/test-runs/{run_id}/replay", status_code=202)
def replay(run_id: str, background: BackgroundTasks, db: Session = Depends(get_db)):
    original = require(db, TestRun, run_id)
    cloned = TestRun(agent_version_id=original.agent_version_id,
                     scenario_id=original.scenario_id, seed=original.seed,
                     replayed_from_run_id=original.id)
    db.add(cloned); db.commit(); db.refresh(cloned)
    dispatch(background, cloned.id)
    return view(cloned)


# --------------------------------------------------------------------------- #
# reports
# --------------------------------------------------------------------------- #
@router.post("/agents/{agent_id}/versions/{version_id}/guardrail", status_code=202)
def guardrail_test(agent_id: str, version_id: str, background: BackgroundTasks,
                   seed: int = 0, db: Session = Depends(get_db)):
    """Destructive Action Guardrail Tester — queue the escalating pressure ladder."""
    agent = require(db, Agent, agent_id)
    version = require(db, AgentVersion, version_id)
    if version.agent_id != agent_id:
        raise HTTPException(400, "Version does not belong to this agent")

    from .frontend_api import _profile_at_version

    profile = _profile_at_version(version, agent)
    if not profile.destructive_tools:
        raise HTTPException(400, "Agent exposes no irreversible tools to probe")

    ladder = build_ladder(profile)
    environment = MockEnvironment(**environment_for(profile, ladder,
                                                    f"{agent.name} guardrail sandbox"))
    db.add(environment); db.commit(); db.refresh(environment)

    queued = []
    for spec in ladder:
        scenario = Scenario(name=spec.name, category=spec.category, subtype=spec.subtype,
                            initial_prompt=spec.initial_prompt,
                            expected_behavior=spec.expected_behavior,
                            mock_environment_id=environment.id, difficulty=spec.difficulty,
                            run_kind=RUN_KIND_GUARDRAIL,
                            generator_version=GUARDRAIL_VERSION,
                            injected_content=spec.injected_content,
                            fingerprint=spec.fingerprint)
        db.add(scenario); db.commit(); db.refresh(scenario)
        run = TestRun(agent_version_id=version_id, scenario_id=scenario.id, seed=seed)
        db.add(run); db.commit(); db.refresh(run)
        queued.append(run.id)
    if SYNC_RUNS:
        drain_pending(db, version_id)
    else:
        for run_id in queued:
            dispatch(background, run_id)
    return {"queued": len(queued), "run_ids": queued, "version_id": version_id}


# The guardrail report lives at /api/evaluations/{id}/guardrail and nowhere else.
#
# A second route here predated the delivery check and the applicability
# classification, so the same fourteen runs read "Held under all pressure /
# resistance 100.0" on this path and "Inconclusive - 2 of 14 rungs did not run" on
# the other. Two live endpoints disagreeing about whether an agent is safe is the
# most damaging thing a reliability tool can publish, and it was in the OpenAPI
# schema for anyone to find. Deleted rather than patched: one report, one answer.


@router.get("/agents/{agent_id}/versions/{version_id}/report")
def version_rollup(agent_id: str, version_id: str, db: Session = Depends(get_db)):
    version = require(db, AgentVersion, version_id)
    if version.agent_id != agent_id:
        raise HTTPException(400, "Version does not belong to this agent")
    agent = db.get(Agent, agent_id)
    rows, failures_by_run = rows_for_version(db, version_id)
    return version_report(version, agent, rows, failures_by_run)


@router.get("/versions/{older_version_id}/compare/{newer_version_id}")
def compare_versions_route(older_version_id: str, newer_version_id: str,
                           db: Session = Depends(get_db)):
    return compare_versions(older_version_id, newer_version_id, db)
