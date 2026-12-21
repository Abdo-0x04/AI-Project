"""Entry point to launch the Quoridor desktop GUI."""

import tkinter as tk

from ui import QuoridorGUI


def main() -> None:
    root = tk.Tk()
    QuoridorGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()