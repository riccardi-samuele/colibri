"""Export the integrated fork or apply the isolated patch to its pinned parent."""
import argparse
from pathlib import Path
import subprocess
from iq3_calls import REVS


def export(root, patch=None):
    root.mkdir(mode=0o700)
    rev = REVS['base'] if patch else 'HEAD'
    with subprocess.Popen(['git', 'archive', rev, 'c', 'docs/ENVIRONMENT.md'],
                          stdout=subprocess.PIPE) as git:
        subprocess.run(['tar', '-xf', '-'], cwd=root, stdin=git.stdout, check=True)
        if git.wait():
            raise RuntimeError('Export failed')
    if patch:
        path = patch.resolve(strict=True)
        subprocess.run(['git', 'apply', '--check', path], cwd=root, check=True)
        subprocess.run(['git', 'apply', path], cwd=root, check=True)
    if not (root/'c/qwen38_dn_q5.h').is_file():
        raise ValueError('The export lacks the Q5 kernel')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--patch', type=Path)
    args = parser.parse_args()
    export(args.out, args.patch)
    subprocess.run(['make','ARCH=native','qwen38'],cwd=args.out/'c',check=True)
