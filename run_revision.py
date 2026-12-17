"""Entry point for the revised (leakage-safe) evaluation pipeline.

Regenerates results2/revision/*, paper tables and figures from one
prediction set. See lsg/revision.py for the protocol.
"""
from lsg.revision import main

if __name__ == "__main__":
    main()
