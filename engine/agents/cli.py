"""The agent commands of the `research` command line, including synthetic controls and trials."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ..config import resolve_instance
from ..runs import ROLES
from . import STORES, AgentError
from .settings import EFFORTS, PROVIDERS


def add_parsers(sub, add_instance) -> None:
    p = sub.add_parser("tool-server", help="offer one run's tools over MCP on stdin and stdout (started by the launcher)")
    p.add_argument("--run", required=True, metavar="RUN")
    p.add_argument("--instance", required=True, metavar="DIR", help="instance directory; always given explicitly")
    p.set_defaults(func=cmd_tool_server)

    p = sub.add_parser("agent", help="run an agent on a role's tools, score runs, run a trial or the bench")
    asub = p.add_subparsers(dest="what", required=True)

    r = asub.add_parser("run", help="run one agent for one new run; writes a transcript and a summary")
    add_instance(r)
    r.add_argument("--role", required=True, choices=list(ROLES))
    r.add_argument("--signal", help="the developer's assigned signal to fill in for {signal_id}")
    r.add_argument("--strategy", help="one evaluator submission to fill in for {strategy_id}")
    r.add_argument("--store", required=True, choices=STORES, help="intraday offers five-minute bars")
    r.add_argument("--assignment", required=True, metavar="FILE",
                   help="the assignment text: a file, or a name in the instance's assignments/ folder")
    r.add_argument("--variant", metavar="NAME", help="append the method paragraph for this role and store")
    r.add_argument("--model", metavar="M", help="model to use (default: models.<role> in config/budgets.yaml)")
    r.add_argument("--effort", choices=EFFORTS,
                   help="effort level (default: efforts.<role> in config/budgets.yaml, else medium)")
    r.add_argument("--max-turns", type=int, metavar="N", help="default: per_run.max_turns in config/budgets.yaml")
    r.add_argument("--provider", choices=("claude", "codex"), default="claude",
                   help="codex: OpenAI's Codex CLI on a ChatGPT plan, only where codex.own_data in config/agents.yaml is true: "
                        "what the agent sees of your data then goes to OpenAI (docs/bench.md)")
    r.add_argument("--fresh-eyes", action=argparse.BooleanOptionalAction, default=None,
                   help="a finder that does not see (or sees) earlier work, whatever fresh_eyes_share in config/agents.yaml "
                        "says; the record says that it was set and not drawn (docs/fresh-eyes.md)")
    r.add_argument("--web-access", action=argparse.BooleanOptionalAction, default=None,
                   help="a finder or developer that can (or cannot) search and read the web, whatever config/agents.yaml says; on "
                        "the instance's own store only, and with provider codex only where web_tools there is engine (docs/web-access.md)")
    r.set_defaults(func=cmd_agent_run)

    f = asub.add_parser("fresh-eyes", help="set the finder sessions drawn to work without earlier work beside those with it",
                        description="Compares what finder sessions registered that were drawn at random to work with or without "
                                    "the record of earlier work, by model. See docs/fresh-eyes.md.")
    add_instance(f)
    f.add_argument("--early", action="store_true", help="show the result before there are enough sessions on each side")
    f.set_defaults(func=cmd_agent_fresh_eyes)

    w = asub.add_parser("web-access", help="set the sessions drawn to work with web access beside those without it",
                        description="Compares what finder sessions registered, and what developer sessions handed in, that were drawn at "
                                    "random to work with or without web access, by model. See docs/web-access.md.")
    add_instance(w)
    w.add_argument("--early", action="store_true", help="show the result before there are enough sessions on each side")
    w.set_defaults(func=cmd_agent_web_access)

    s = asub.add_parser("score", help="compare what ended runs registered with the relationships known to be in a store")
    add_instance(s)
    s.add_argument("runs", nargs="+", metavar="RUN", help="a run id, or INSTANCE_DIR:RUN for a run of another instance")
    s.add_argument("--answers", required=True, metavar="FILE", help="the known relationships, kept in the instance")
    s.add_argument("--out", required=True, metavar="DIR", help="folder for scorecard.json and scorecard.txt, outside the repository")
    s.set_defaults(func=cmd_agent_score)

    c = asub.add_parser("control", help="build a synthetic instance with frozen submissions and private answers")
    c.add_argument("--role", choices=["evaluator"], required=True)
    c.add_argument("--out", required=True, metavar="DIR")
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--parallel", type=int, metavar="K",
                   help="evaluations to run at once (1 to 4; default: up to 4)")
    c.set_defaults(func=cmd_agent_control)

    m = asub.add_parser("intraday-market", help="make a throwaway five-minute market and private answers")
    m.add_argument("--out", required=True, metavar="DIR", help="new instance directory outside the repository")
    m.add_argument("--market", required=True, choices=["planted", "noise", "developer"])
    m.add_argument("--seed", type=int, default=0)
    m.set_defaults(func=cmd_intraday_market)

    t = asub.add_parser("trial", help="run independent agents, each on its own ledger, and report")
    add_instance(t)
    t.add_argument("--role", default="finder", choices=list(ROLES))
    t.add_argument("--store", required=True, choices=STORES, help="intraday offers five-minute bars")
    t.add_argument("--out", required=True, metavar="DIR", help="output folder, outside the repository and the instance")
    t.add_argument("--assignment", metavar="FILE",
                   help="default: the role's open assignment, or evaluator_one.md with --each-strategy")
    t.add_argument("--each-strategy", action="store_true", help="give each pending strategy its own evaluator")
    t.add_argument("--allow-holdout", action="store_true", help="allow holdout release in evaluator trial copies only")
    t.add_argument("--variants", metavar="LIST", help="method paragraphs to use, one per run in turn, e.g. a,b,c")
    t.add_argument("--runs", type=int, metavar="N", help="number of runs (default: one per variant, or 1)")
    t.add_argument("--answers", metavar="FILE", help="score against finder relationships or evaluator control answers")
    t.add_argument("--parallel", type=int, metavar="K", help="agents at once (default: parallel in config/agents.yaml)")
    t.add_argument("--model", metavar="M")
    t.add_argument("--effort", choices=EFFORTS)
    t.add_argument("--max-turns", type=int, metavar="N")
    t.add_argument("--instances-dir", metavar="DIR", help="where the throwaway instances go (default: <out>/instances)")
    t.add_argument("--seed-ledger", metavar="INSTANCE_DIR",
                   help="start every throwaway instance with a copy of this instance's ledger (for a developer trial: "
                        "the registered signals to work from)")
    t.add_argument("--keep", action=argparse.BooleanOptionalAction, default=True,
                   help="keep the throwaway instances afterwards (default); --no-keep copies each ledger's files "
                        "into the output folder and deletes them")
    t.set_defaults(func=cmd_agent_trial)

    b = asub.add_parser("bench", help="try one or two set-ups of texts and settings on made-up markets and score them",
                        description="Builds made-up markets with and without planted effects, runs finders on "
                                    "each under every set-up, scores what they registered against the generator's own "
                                    "series, and writes a scorecard. See docs/bench.md.")
    b.add_argument("--out", required=True, metavar="DIR", help="a new or empty output folder, outside the repository")
    b.add_argument("--setup", action="append", default=[], metavar="[NAME=]DIR",
                   help="a folder laid out like an instance, holding what differs from the templates (roles/, "
                        "assignments/, config/budgets.yaml, agents.yaml, runner.yaml, bench.yaml); an instance's own "
                        "folder will do, and `templates` means the templates as they are. Give it once, or twice to "
                        "compare (default: templates)")
    b.add_argument("--runs", type=int, default=None, metavar="N",
                   help="agent runs for each set-up on each market (default 1 for developer and developer-deep, 6 for developer-mixed, 5 for earlier-work, 2 for graded, 4 for sources, marketwide and stocks, 3 otherwise)")
    b.add_argument("--suite", choices=("basic", "hard", "questions", "graded", "sources", "marketwide", "stocks", "developer", "earlier-work",
                                        "developer-deep", "developer-mixed"), default="basic",
                   help="daily benchmark suite (default basic)")
    b.add_argument("--markets", type=int, metavar="N", help="planted markets on consecutive seeds (or markets per situation "
                   "for developer, earlier-work and developer-deep, or in all for developer-mixed; defaults: 10 developer-mixed, 9 earlier-work, 8 developer-deep, 5 graded/sources/marketwide/stocks, "
                   "3 hard/questions/developer, 1 basic)")
    b.add_argument("--earlier", type=int, metavar="N",
                   help="earlier-work suite: earlier strategies each ledger holds beside the recorded one, 1 to 4 "
                        "(default 2; each adds about 3 processor minutes a market)")
    b.add_argument("--shared-record", action="store_true",
                   help="marketwide suite: the sessions of a market run one after the other, each starting with the ledger "
                        "the one before left; --runs is then the sessions in a row (default 7)")
    b.add_argument("--rows", type=int, metavar="N", help="with --shared-record: rows of sessions on each market (default 1)")
    b.add_argument("--stop-after", type=int, metavar="S", help="with --shared-record: end a row once S sessions in a row have added no "
                                                               "confirmed effect; --runs is then the most it may have")
    b.add_argument("--reserved", action="store_true", help="final hard, questions, graded, sources, marketwide, stocks, developer, earlier-work, developer-deep or developer-mixed check on separate seeds, totals only")
    b.add_argument("--findable-floor", type=float, metavar="X", help="marketwide suite: pass over markets with fewer than X findable "
                   "effects, worked out before any session (docs/bench.md; default: take every market)")
    b.add_argument("--seed", type=int, default=0, help="first market seed, or offset with --reserved (default 0)")
    b.add_argument("--assignment", metavar="FILE", help="the agent's assignment, unless the set-up's bench.yaml names one (default: finder_open.md or developer_open.md)")
    b.add_argument("--variants", metavar="LIST", help="method paragraphs to use, one per run in turn, e.g. a,b,c")
    b.add_argument("--provider", choices=PROVIDERS, help="unless bench.yaml names one (default from config/agents.yaml)")
    b.add_argument("--smoke", action="store_true", help="one basic finder session on the planted market only")
    b.add_argument("--model", metavar="M", help="model for every agent of a set-up whose bench.yaml names none "
                                               "(default: the set-up's config/budgets.yaml)")
    b.add_argument("--effort", choices=EFFORTS, help="effort level for every agent of a set-up whose bench.yaml names "
                                                    "none (default: the set-up's config/budgets.yaml, else medium)")
    b.add_argument("--max-turns", type=int, metavar="N", help="turns for every agent, unless the set-up's bench.yaml says")
    b.add_argument("--parallel", type=int, metavar="K", help="agents at once, over all markets and set-ups "
                                                             "(default: config/agents.yaml)")
    b.add_argument("--score-parallel", type=int, metavar="K",
                   help="developer, earlier-work, developer-deep and developer-mixed suites: strategy replays at once while scoring, which goes on while "
                        "sessions run (default: a third of the processors)")
    b.add_argument("--market-store", metavar="DIR", help="where built markets are kept to be used again, or `none` to build "
                   "every market anew (default: the folder market-store beside the output folder; none with --smoke)")
    b.add_argument("--build-parallel", type=int, metavar="K", help="markets built at once "
                   "(default: --score-parallel, else a third of the processors)")
    b.add_argument("--evaluator", action="store_true",
                   help="also review the evaluator's control set under each set-up (builds it first: several minutes)")
    b.add_argument("--evaluator-control", metavar="DIR",
                   help="a control instance already built with `research agent control --role evaluator`, to review")
    b.add_argument("--keep", action=argparse.BooleanOptionalAction, default=True,
                   help="keep each run's throwaway instance (default); --no-keep keeps only its records")
    b.set_defaults(func=cmd_agent_bench)

    cmp_p = asub.add_parser("compare", help="compare finished graded, sources, marketwide, stocks, developer, earlier-work, developer-deep or developer-mixed bench scorecards on the same markets",
                            description="Compares finished `--suite graded`, `sources`, `marketwide`, `stocks`, `developer`, "
                                        "`earlier-work`, `developer-deep` or `developer-mixed` scorecards built on the same markets and generator version (even from different "
                                        "engine commits) by dealing sessions between versions within each market. Give `FIRST SECOND`, "
                                        "or pool several runs per side with `--first DIR ... --second DIR ...`.")
    cmp_p.add_argument("first", nargs="?", metavar="FIRST", help="baseline scorecard.json or bench output directory")
    cmp_p.add_argument("second", nargs="?", metavar="SECOND", help="candidate scorecard.json or bench output directory")
    cmp_p.add_argument("--first", dest="first_runs", action="extend", nargs="+", metavar="DIR",
                       help="baseline scorecard(s) or bench output director(ies) to pool (repeatable)")
    cmp_p.add_argument("--second", dest="second_runs", action="extend", nargs="+", metavar="DIR",
                       help="candidate scorecard(s) or bench output director(ies) to pool (repeatable)")
    cmp_p.add_argument("--setup-a", metavar="NAME", help="set-up name in the first scorecard(s) (needed if one holds two)")
    cmp_p.add_argument("--setup-b", metavar="NAME", help="set-up name in the second scorecard(s) (needed if one holds two)")
    cmp_p.add_argument("--json", action="store_true", dest="as_json", help="print the comparison as JSON")
    cmp_p.set_defaults(func=cmd_agent_compare)

    ex = asub.add_parser("extend-shared", help="run more sessions in the rows of a benchmark made with --shared-record",
                         description="Goes on from an output folder of `agent bench --shared-record`, finished or interrupted, with the "
                                     "markets, texts and settings kept there. Refuses if they or the engine changed since.")
    ex.add_argument("out", metavar="OUT", help="the output folder")
    ex.add_argument("--add", type=int, required=True, metavar="N",
                    help="sessions to add to every row; 0 only holds those that an interruption left out")
    ex.add_argument("--stop-after", type=int, metavar="S", help="a new stop rule for the rows, 0 for none (without it: the rule they have)")
    ex.add_argument("--parallel", type=int, metavar="K", help="agents at once, over all rows (default: config/agents.yaml)")
    ex.set_defaults(func=cmd_agent_extend_shared)

    sh = asub.add_parser("compare-shared", help="set finder sessions that share a record against independent ones on the same markets",
                         description="Sets the different planted effects that a row of sessions on one record reaches against what "
                                     "as many independent sessions reach, of the same model (--own) and of another (--other). "
                                     "See docs/bench.md, \"Sessions that share a record\".")
    sh.add_argument("shared", metavar="OUT", help="a finished `agent bench --shared-record`")
    sh.add_argument("--own", nargs="+", default=[], metavar="DIR", help="finished benchmark(s) of the same model without --shared-record")
    sh.add_argument("--other", nargs="+", default=[], metavar="DIR", help="the same for another model, to say what accounts for the gap")
    for name, what in (("--setup", "the shared record"), ("--own-setup", "--own"), ("--other-setup", "--other")):
        sh.add_argument(name, metavar="NAME", help=f"set-up of {what} (needed if it holds two)")
    sh.add_argument("--json", action="store_true", dest="as_json", help="print the comparison as JSON")
    sh.set_defaults(func=cmd_agent_compare_shared)

    v = asub.add_parser("review-sessions", help="say where a finished bench's sessions lost points, and propose one change",
                        description="Follows every session of a finished graded, sources, marketwide, stocks, developer, earlier-work, developer-deep or developer-mixed bench and writes where "
                                    "points were lost, then has one model session without tools name the causes and propose "
                                    "one change. It changes nothing. Written to OUT/private/review-<set-up>/.")
    v.add_argument("out", metavar="OUT", help="the finished bench's output directory")
    v.add_argument("--setup", metavar="NAME", help="the set-up to review (needed if the bench holds two)")
    v.add_argument("--requests", metavar="INSTANCE", help="also show the reviewer the tool requests in this instance's ledger, masked")
    v.add_argument("--model", metavar="M", help="model of the reviewer (default: models.session_reviewer in the set-up's budgets.yaml)")
    v.add_argument("--effort", choices=EFFORTS, help="effort level (default: efforts.session_reviewer there, else medium)")
    v.add_argument("--digest-only", action="store_true", help="stop after the digest: no model is asked")
    v.set_defaults(func=cmd_agent_review_sessions)

    y = asub.add_parser("survey-sessions", help="rank what gets in the agents' way over many sessions, real ones, a bench's or both",
                        description="Reads the finder and developer sessions of a real instance and of finished benches and ranks failing "
                                    "calls, repeated failures, unused budget and tools, endings and tool requests by how many sessions they "
                                    "touch. It uses no model unless --reasons is given, changes nothing and shows no result of the "
                                    "research. Real sessions and bench sessions stand side by side.")
    y.add_argument("--instance", metavar="DIR", help="a real instance; always given explicitly")
    y.add_argument("--since", metavar="DATE", help="only the instance's sessions begun on this day (UTC) or later, such as 2026-01-31")
    y.add_argument("--bench", action="append", default=[], metavar="OUT", help="a finished bench's output directory; give it as often as you like")
    y.add_argument("--role", choices=("finder", "developer"), help="only this role (default: both, apart)")
    y.add_argument("--out", metavar="DIR", help="folder for the page (default: a new one under the instance's reports/session-survey/)")
    y.add_argument("--parallel", type=int, default=4, metavar="K", help="processes that read sessions at once (default 4)")
    y.add_argument("--reasons", action="store_true", help="also have one model session without tools sort why sessions stopped, into a few groups")
    y.add_argument("--model", metavar="M", help="model for --reasons (default: models.session_reviewer in the budgets.yaml of the instance, "
                                                "or of the first bench's first set-up)")
    y.add_argument("--effort", choices=EFFORTS, help="effort level for --reasons (default: efforts.session_reviewer there, else medium)")
    y.set_defaults(func=cmd_agent_survey_sessions)


def cmd_tool_server(args) -> int:
    from .toolserver import run_server

    return run_server(args.instance, args.run)


def cmd_agent_fresh_eyes(args) -> int:
    from .fresh_eyes import report

    for line in report(resolve_instance(args.instance), args.early):
        print(line)
    return 0


def cmd_agent_web_access(args) -> int:
    from .web_access import report

    for line in report(resolve_instance(args.instance), args.early):
        print(line)
    return 0


def cmd_agent_run(args) -> int:
    from . import features, web_access
    from .fresh_eyes import choose
    from .launcher import run_agent, signals_registered, terminate_as_interrupt

    inst = resolve_instance(args.instance)
    fresh_eyes = choose(inst, args.role, args.store, args.assignment, args.fresh_eyes)
    web = web_access.choose(inst, args.role, args.store, args.web_access, args.provider, args.assignment)
    drew = features.choose(inst, args.role, args.store)
    try:
        with terminate_as_interrupt():
            api = None
            if args.provider == "codex":
                from .codex import Codex
                api = Codex.for_own_data(inst, args.role, args.store, args.assignment, args.model, args.effort, signal_id=args.signal, web=web, features=drew,
                                         say=lambda text: print(text, file=sys.stderr, flush=True))
            summary = run_agent(inst, args.role, args.store, args.assignment, args.variant, args.model, args.max_turns,
                                effort=args.effort, strategy_id=args.strategy, signal_id=args.signal, bench_api=api,
                                fresh_eyes=fresh_eyes, web=web, features=drew)
    except KeyboardInterrupt:
        print("interrupted: the agent was stopped, its run ended and its folders removed", file=sys.stderr)
        return 130
    from ..registered import hand_over
    hand_over(inst, summary)                 # the session has closed; nothing of this reaches it
    head = (f"Run {summary['run']} {summary['ended']}: {summary.get('turns')} turns, "
            f"{(summary.get('tool_calls') or {}).get('total', 0)} tool calls, {summary.get('trials', 0)} trials, ")
    if args.role == "evaluator":
        print(head + f"{len(summary.get('evaluations', []))} evaluation(s), assignment "
              + ("finished" if summary.get("assignment_finished") else "unfinished") + ".")
    elif args.role == "developer":
        print(head + f"{summary.get('backtests', 0)} backtest(s), {len(summary.get('strategies_submitted') or [])} "
              f"strateg(ies) submitted, {len(summary.get('declines') or [])} decline(s).")
    else:
        print(head + f"{signals_registered(summary)} signal(s) registered, report_nothing_found "
              + ("called" if summary.get("nothing_found_reported") else "not called") + ".")
    print(f"Summary: {summary.get('summary_file')}")
    print(f"Transcript: {summary.get('transcript_file')}")
    if summary["ended"] == "gate_failure":
        print(f"error: the session was stopped at the gate: {summary['detail']}", file=sys.stderr)
        return 2
    if summary["ended"] != "finished":
        print(f"The agent did not finish normally: {summary['ended']}"
              + (f" ({summary['detail']})" if summary.get("detail") else ""), file=sys.stderr)
        return 1
    return 0


def cmd_agent_score(args) -> int:
    from .scoring import format_scorecard, parse_run_spec, score_runs

    default = resolve_instance(args.instance) if any(":" not in spec for spec in args.runs) else None
    specs = [parse_run_spec(spec, default) for spec in args.runs]
    card = score_runs(specs, args.answers, args.out)
    print(format_scorecard(card), end="")
    print(f"\nWritten to {args.out}")
    if card["answers"]["expect_nothing"] and not card["summary"]["passed"]:
        return 1
    return 0


def cmd_agent_control(args) -> int:
    from .controls import build_control

    if args.seed < 0:
        raise AgentError("--seed must be non-negative")
    path = build_control(args.out, args.seed, workers=args.parallel)
    print(f"Control instance: {path.parent.parent} (store: disguised)")
    print(f"Private answers: {path}")
    return 0


def cmd_intraday_market(args) -> int:
    from ..intraday_market import build_intraday_market

    developer = args.market == "developer"
    inst, answers = build_intraday_market(args.out, args.seed, planted=args.market != "noise", developer=developer)
    print(f"{'Developer' if developer else 'Finder'} instance: {inst.path} (store: intraday)")
    print(f"Private answers: {answers}")
    return 0


def cmd_agent_trial(args) -> int:
    from .launcher import terminate_as_interrupt
    from .trial import MANIFEST, REPORT, run_trial

    source = resolve_instance(args.instance)
    variants = [v.strip() or None for v in args.variants.split(",")] if args.variants else None
    if variants:
        variants = [None if v in (None, "none") else v for v in variants]

    def say(text: str) -> None:
        print(text, file=sys.stderr, flush=True)

    try:
        with terminate_as_interrupt():
            manifest = run_trial(source, args.out, args.store, args.assignment, args.role, variants, args.runs,
                                 args.answers, args.parallel, args.model, args.max_turns, args.instances_dir,
                                 args.keep, say, args.seed_ledger, each_strategy=args.each_strategy,
                                 allow_holdout=args.allow_holdout, effort=args.effort)
    except KeyboardInterrupt:
        print(f"interrupted: the agents were stopped and their runs ended; see {args.out}/{MANIFEST}", file=sys.stderr)
        return 130
    for r in manifest["runs"]:
        print(f"run {r['label']}: {r['ended']}" + (f" ({r['detail']})" if r.get("detail") else "")
              + f"  instance: {r['instance']}" + ("" if r["instance_kept"] else " (deleted)"))
    print(f"Report: {args.out}/{REPORT}")
    if manifest.get("scorecard") is not None:
        print(f"Scorecard: {args.out}/scorecard.txt")
    if args.keep:
        print("The throwaway instances were kept. They share the source's data lake: delete their directories "
              "when you are done, and never run purge-data on them.")
    return 0 if all(r["ended"] == "finished" for r in manifest["runs"]) else 1


def cmd_agent_bench(args) -> int:
    from .bench import SCORECARD_TEXT, format_bench, read_setup, run_bench
    from .launcher import terminate_as_interrupt
    from .pool import DEVELOPER_SUITES
    from .scoring_jobs import default_limit
    from .session_survey import survey_bench

    store = args.market_store or ("none" if args.smoke else Path(args.out).expanduser().resolve().parent / "market-store")
    variants = [v.strip() for v in args.variants.split(",") if v.strip()] if args.variants else None

    def say(text: str) -> None:
        print(text, file=sys.stderr, flush=True)

    try:
        with terminate_as_interrupt():
            card = run_bench(args.out, [read_setup(spec) for spec in args.setup], runs=args.runs, seed=args.seed,
                             suite=args.suite, markets=args.markets, reserved=args.reserved,
                             assignment=args.assignment, variants=variants, model=args.model,
                             provider=args.provider, smoke=args.smoke,
                             effort=args.effort, max_turns=args.max_turns, parallel=args.parallel,
                             score_parallel=args.score_parallel, earlier=args.earlier, shared_record=args.shared_record,
                             rows=args.rows, stop_after=args.stop_after, keep=args.keep, evaluator=args.evaluator,
                             evaluator_control=args.evaluator_control, market_store=None if store == "none" else store,
                             findable_floor=args.findable_floor,
                             build_parallel=default_limit() if args.build_parallel is args.score_parallel is None else args.build_parallel,
                             say=say)
    except KeyboardInterrupt:
        # the folder run_bench wrote to; its first scorecard comes before the first agent, so one does not mean any ran
        scorecard = Path(args.out).expanduser().resolve() / SCORECARD_TEXT
        print(f"interrupted: any running agents were stopped; {scorecard} holds what had finished and says what is "
              "missing" if scorecard.is_file() else "interrupted before any agent started; no scorecard was written",
              file=sys.stderr)
        return 130
    print(format_bench(card), end="")
    print(f"\nWritten to {args.out}/{SCORECARD_TEXT}")
    try:
        print(f"What got in the agents' way, and the tools they asked for: {survey_bench(args.out)}")
    except Exception as e:                   # an extra: it never costs a benchmark its result
        print(f"no survey of the sessions: {e}", file=sys.stderr)
    if args.keep:
        print("The throwaway instances were kept: delete the output folder when you are done.")
    reviewed = list((card["evaluator"] or {}).get("setups", {}).values())
    if args.suite in DEVELOPER_SUITES:
        done = all(c["finished"] == c["sessions"] for c in card["totals"]["overall"].values())
    elif args.suite in ("hard", "questions", "graded", "sources", "marketwide", "stocks"):
        done = all(c["finished"] == c["sessions"] for group in card["totals"].values() for c in group.values())
    else:
        done = all(c["finished"] == len(c["runs"]) for cells in card["cells"].values() for c in cells.values())
    done = done and all(c["finished"] == c["sessions"] for c in reviewed)
    return 0 if done else 1


def cmd_agent_compare(args) -> int:
    import json
    from .graded_scorecard import compare_scorecards, format_comparison

    pos = [p for p in (args.first, args.second) if p is not None]
    if pos and (args.first_runs or args.second_runs):
        raise AgentError("give either FIRST SECOND or --first ... --second ..., not both")
    if pos:
        if len(pos) != 2:
            raise AgentError("compare needs two sides: FIRST SECOND, or --first ... --second ...")
        first_arg, second_arg = pos[0], pos[1]
    else:
        if not args.first_runs or not args.second_runs:
            raise AgentError("compare needs both sides: FIRST SECOND, or --first ... --second ...")
        first_arg = args.first_runs[0] if len(args.first_runs) == 1 else args.first_runs
        second_arg = args.second_runs[0] if len(args.second_runs) == 1 else args.second_runs

    result = compare_scorecards(first_arg, second_arg, setup_a=args.setup_a, setup_b=args.setup_b)
    if args.as_json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(format_comparison(result), end="")
    return 0


def cmd_agent_extend_shared(args) -> int:
    from .bench import SCORECARD_TEXT, format_bench
    from .rows import extend
    from .session_survey import survey_bench

    try:
        card = extend(args.out, args.add, stop_after=args.stop_after, parallel=args.parallel)
    except KeyboardInterrupt:
        print(f"interrupted: {args.out}/{SCORECARD_TEXT} holds what had finished; `agent extend-shared {args.out} --add 0` holds the rest",
              file=sys.stderr)
        return 130
    print(format_bench(card), end="")
    print(f"\nWritten to {args.out}/{SCORECARD_TEXT}")
    try:
        print(f"What got in the agents' way, and the tools they asked for: {survey_bench(args.out)}")
    except Exception as e:                   # an extra, as above
        print(f"no survey of the sessions: {e}", file=sys.stderr)
    return 0 if all(c["finished"] == c["sessions"] for group in card["totals"].values() for c in group.values()) else 1


def cmd_agent_compare_shared(args) -> int:
    import json
    from .shared_record import compare_shared, format_shared_comparison

    result = compare_shared(args.shared, args.own, args.other, setup=args.setup, own_setup=args.own_setup, other_setup=args.other_setup)
    print(json.dumps(result, indent=2, ensure_ascii=False) + "\n" if args.as_json else format_shared_comparison(result), end="")
    return 0


def cmd_agent_review_sessions(args) -> int:
    from .launcher import terminate_as_interrupt
    from .session_review import review_sessions

    try:
        with terminate_as_interrupt():
            folder, text, kept_the_rules = review_sessions(
                args.out, args.setup, requests=args.requests, model=args.model, effort=args.effort,
                digest_only=args.digest_only, say=lambda line: print(line, file=sys.stderr, flush=True))
    except KeyboardInterrupt:
        print("interrupted: the reviewer, if it had started, was stopped", file=sys.stderr)
        return 130
    print(text, end="")
    print(f"\nWritten to {folder}")
    return 0 if kept_the_rules else 1


def cmd_agent_survey_sessions(args) -> int:
    from .launcher import terminate_as_interrupt
    from .session_survey import survey_sessions

    if not args.reasons and (args.model or args.effort):
        raise AgentError("--model and --effort are for --reasons")
    try:
        with terminate_as_interrupt():
            folder, text = survey_sessions(args.instance, args.bench, since=args.since, role=args.role, out=args.out, parallel=args.parallel,
                                           reasons=args.reasons, model=args.model, effort=args.effort,
                                           say=lambda line: print(line, file=sys.stderr, flush=True))
    except KeyboardInterrupt:
        print("interrupted: the survey is not complete", file=sys.stderr)
        return 130
    print(text, end="")
    print(f"\nWritten to {folder}")
    return 0


__all__ = ["add_parsers", "AgentError"]
