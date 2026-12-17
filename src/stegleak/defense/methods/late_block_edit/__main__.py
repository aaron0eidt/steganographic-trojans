import sys

from stegleak.defense.methods.cli import main

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], only_type="late_block_edit"))
