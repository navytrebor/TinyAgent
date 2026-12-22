import json
import inspect
import textwrap

HAS_NOTEBOOK_DEPS = True
try:
    import rich
    import pygments
except ImportError:
    HAS_NOTEBOOK_DEPS = False
    

class Renderable:
    """Base for display helpers used in notebook environments (Jupyter, Marimo, etc.).

    Constructors are dependency-free; only rendering requires `rich` and `pygments`.
    Subclasses override `_render_html`.
    """

    def _repr_html_(self):
        if not HAS_NOTEBOOK_DEPS:
            return (
                f"<i>{type(self).__name__}: install `rich` and `pygments` "
                f"to render this object.</i>"
            )
        return self._render_html()

    def _render_html(self) -> str:
        raise NotImplementedError


def _get_source(source):
    """Extract source code, optionally for a specific method or property."""
    if type(source) is property:
        src = inspect.getsource(source.fget)
    else:
        src = inspect.getsource(source)
    return textwrap.dedent(src)

class TrajectoryViewer:
    """Display a trajectory as plain text in a Python shell.

    In the shell, type `TrajectoryViewer(agent.trajectory)`.
    In a script, use `print(TrajectoryViewer(agent.trajectory))`.
    """

    def __init__(self, trajectory):
        self.trajectory = trajectory

    def __repr__(self) -> str:
        if not self.trajectory.runs:
            return "Trajectory is empty: call agent.run(...) first."
        return "\n\n".join(
            self._render_run(run_index, run)
            for run_index, run in enumerate(self.trajectory.runs, start=1)
        )

    def _format(self, value) -> str:
        if isinstance(value, (dict, list)):
            return json.dumps(value, indent=2, default=str, ensure_ascii=False)
        return str(value)

    def _render_step(self, step_index, step) -> str:
        if step.action:
            kind = step.action.get("tool", "action")
        elif step.answer is not None:
            kind = "Final answer"
        else:
            kind = "Thinking"

        lines = [f"  Step {step_index} - {kind}"]
        for label, value in vars(step).items():
            if value is not None and value != "" and value != {}:
                lines.append(f"    {label.upper()}:")
                lines.append(textwrap.indent(self._format(value), " " * 6))
        return "\n".join(lines)

    def _render_run(self, run_index, run) -> str:
        header = f"=== Run {run_index} ===\nQuery: {run['query']}"
        steps = [
            self._render_step(step_index, step)
            for step_index, step in enumerate(run["steps"], start=1)
        ]
        return "\n\n".join([header, *steps])
