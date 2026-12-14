import gc
import json
import mmap
import multiprocessing
import os
import socket
import subprocess
import time
import unicodedata
import warnings
from collections import defaultdict
from datetime import datetime
from functools import lru_cache
from typing import Any, Dict, List, Literal, Tuple

import chromadb
# from langchain_community.llms import OpenAI
from google import genai
from google.genai import types
import numpy as np
import pandas as pd
import regex as re
import tiktoken
import requests
import spacy
import torch
import urllib3
from chromadb import Client
from chromadb.config import Settings
from chromadb.utils import embedding_functions
from chromadb.utils.embedding_functions import \
    SentenceTransformerEmbeddingFunction
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from langchain.chains import RetrievalQA
from langchain.llms.base import LLM
from langchain.prompts import PromptTemplate
from langchain.schema import Document
from langchain.text_splitter import CharacterTextSplitter, TokenTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings
from openai import OpenAI
from sentence_transformers import SentenceTransformer, util
from termcolor import colored, cprint
from tqdm.auto import tqdm
from transformers import AutoTokenizer
