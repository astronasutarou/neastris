#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Scenes for general surface meshes with mutual facet occultation."""

from dataclasses import dataclass

from .base import BaseScene

__all__ = ['Scene']


@dataclass(frozen=True, eq=False)
class Scene(BaseScene):
    """Abstract scene for a general surface mesh.

    Heating harmonics and observer visibility must be supplied before
    this class can be instantiated. Arguments are the same as BaseScene.
    """
