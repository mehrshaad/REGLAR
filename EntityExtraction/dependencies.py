import json
import os
import re
from typing import Any, Dict, Optional, List

import requests
import urllib3
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from termcolor import colored, cprint
