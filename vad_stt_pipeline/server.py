#!/usr/bin/env python3
"""Root entrypoint launcher for Web UI Server.
Delegates to services.web_server.
"""
from services.web_server import PipelineHandler, REQUIRED_ASSETS, main

if __name__ == "__main__":
    main()
