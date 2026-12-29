"""Open the frozen new-label report using the existing local review server."""
from pathlib import Path
import webbrowser
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.grid.open_grid_labeler import open_labeler


if __name__=='__main__':
    root=Path(__file__).resolve().parents[2]
    if not (root/'output/grid_20261105/ground_labels_20261107/index.html').is_file():
        raise SystemExit('Build the report with tools/grid/verify_ground_labels.py first.')
    state=open_labeler(no_browser=True)
    url=state['url'].split('/label')[0]+'/output/grid_20261105/ground_labels_20261107/index.html'
    if not webbrowser.open(url,new=2):raise SystemExit('Open '+url)
    print(url)
