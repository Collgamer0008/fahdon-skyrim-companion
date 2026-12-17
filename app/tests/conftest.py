"""Tests never send anything to Jev (a hosted service): the local router does the sorting."""
import os

os.environ["FAHDON_JEV"] = "off"
