"""Tasks, agents and scorers exposed to Inspect (``[project.entry-points.inspect_ai]``).

Anything imported here is addressable by name, e.g.
``inspect eval agentic_evals/earth_bench --solver agentic_evals/langgraph_react``.
"""

# ruff: noqa: F401

from agentic_evals.agents.langfuse_scores import LangfuseScores as _langfuse_scores
from agentic_evals.agents.langgraph_react import langgraph_react
from agentic_evals.agents.specialists import langgraph_specialists
from agentic_evals.max_tokens import UncappedMaxTokens as _uncapped_max_tokens
from agentic_evals.openai_compat import install as _install_openai_compat

# inspect-wandb opens the W&B run in on_task_start. Importing it here registers
# that hook before WandbCompare, so our hook runs after wandb.init and can name
# the run. Entry points load this module before inspect-wandb's own.
import inspect_wandb.models.hooks as _inspect_wandb_models_hooks  # noqa: F401

from agentic_evals.wandb_compare import WandbCompare as _wandb_compare
from agentic_evals.scorers.judges import trajectory_judge
from agentic_evals.tasks.complexfuncbench.scorers import complexfuncbench_scorer
from agentic_evals.tasks.complexfuncbench.task import complexfuncbench
from agentic_evals.tasks.earth_bench.scorers import earth_bench_scorer
from agentic_evals.tasks.earth_bench.task import earth_bench
from agentic_evals.tasks.eo_gym.scorers import eo_gym_early_stop, eo_gym_pooled, eo_gym_scorer
from agentic_evals.tasks.eo_gym.task import eo_gym
from agentic_evals.tasks.geobenchx.scorers import (
    geobenchx_merged,
    geobenchx_panel,
    geobenchx_scorer,
    geobenchx_steps,
)
from agentic_evals.tasks.geobenchx.task import geobenchx
from agentic_evals.tasks.geonatureagent.scorers import (
    geonatureagent_paper_runs,
    geonatureagent_seeds,
    geonatureagent_v5,
)
from agentic_evals.tasks.geonatureagent.task import geonatureagent
from agentic_evals.tasks.openearthagent.scorers import (
    openearthagent_scorer,
    openearthagent_step,
)
from agentic_evals.tasks.openearthagent.task import openearthagent
from agentic_evals.tasks.taskbench.scorers import taskbench_scorer
from agentic_evals.tasks.taskbench.task import taskbench

_install_openai_compat()
