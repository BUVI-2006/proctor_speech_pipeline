#!/usr/bin/env python3
"""Root entrypoint launcher for Parakeet-TDT STT Server.
Delegates to services.stt_service.
"""
from services.stt_service import app, main

if __name__ == "__main__":
    main()
