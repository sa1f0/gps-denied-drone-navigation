"""Open the selected-flight review using the existing local review server."""
import sys
import webbrowser
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.grid.open_grid_labeler import open_labeler

if __name__=='__main__':
    status=open_labeler(no_browser=True)
    url=status['url'].split('/label')[0]+'/output/grid_20261105/segment_365_452/index.html'
    if not webbrowser.open(url,new=2):raise RuntimeError('Open '+url)
    print(url)
