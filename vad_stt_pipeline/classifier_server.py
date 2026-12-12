#!/usr/bin/env python3
"""Root entrypoint launcher for EfficientAT Audio Classifier Server.
Delegates to services.classifier_service.
"""
from services.classifier_service import app, main

if __name__ == "__main__":
    main()
