"""Make a self-contained offline recording-review page."""
import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build(output):
    template = (HERE/'lab_review.template.html').read_text(encoding='utf-8')
    marker = '/*__LAB_REVIEW_ENGINE__*/'
    if template.count(marker) != 1:
        raise ValueError('Review template must contain one engine placeholder')
    script = (HERE/'lab_review_engine.js').read_text(encoding='utf-8')
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(template.replace(marker,script),encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    build(parser.parse_args().output)
