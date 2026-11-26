"""Launch the Clip Finder desktop application with ``python -m clipfinder.gui``."""

import multiprocessing

from clipfinder.gui.app import main

if __name__ == "__main__":
	multiprocessing.freeze_support()
	raise SystemExit(main())