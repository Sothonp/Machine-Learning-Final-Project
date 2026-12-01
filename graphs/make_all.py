import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))   # so the make_slide*.py files can import each other
sys.path.insert(0, str(ROOT))   # so the pipeline package can be imported

import make_slide4_figure       # noqa: E402  (these need the paths above)
import make_slide6_figure       # noqa: E402
import make_slide9_figure       # noqa: E402
import make_slide10_figure      # noqa: E402
import make_slide11_figure      # noqa: E402
import make_flowchart_figure    # noqa: E402
from pipeline.step7_analysis import plot_results   # noqa: E402

OUT_DIR = HERE / "result"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for script in (make_slide4_figure, make_slide6_figure, make_slide9_figure,
                   make_slide10_figure, make_slide11_figure, make_flowchart_figure):
        script.main()
    for path in plot_results(OUT_DIR):
        print("saved", path)


if __name__ == "__main__":
    main()
