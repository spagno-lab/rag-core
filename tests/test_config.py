"""Tests for BaseAppSettings configuration."""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest

from rag_core.config import BaseAppSettings


class TestBaseAppSettings:
    def test_default_values(self):
        settings = BaseAppSettings()
        assert settings.embedding_model == "all-MiniLM-L6-v2"
        assert settings.chroma_persist_dir == "./chroma_data"
        assert settings.rate_limit_messages == 20
        assert settings.rate_limit_window_seconds == 60
        assert settings.port == 8000
        assert settings.rag_top_k == 5
        assert settings.rag_similarity_threshold == 0.3

    def test_admin_ids_empty(self):
        settings = BaseAppSettings(admin_user_ids="")
        assert settings.admin_ids == set()

    def test_admin_ids_single(self):
        settings = BaseAppSettings(admin_user_ids="12345")
        assert settings.admin_ids == {12345}

    def test_admin_ids_multiple(self):
        settings = BaseAppSettings(admin_user_ids="100,200,300")
        assert settings.admin_ids == {100, 200, 300}

    def test_admin_ids_with_spaces(self):
        settings = BaseAppSettings(admin_user_ids=" 100 , 200 ")
        assert settings.admin_ids == {100, 200}

    def test_admin_ids_malformed_ignored(self):
        # Security: malformed entries should not crash
        settings = BaseAppSettings(admin_user_ids="100,notanint,200")
        assert settings.admin_ids == {100, 200}

    def test_admin_ids_only_malformed_returns_empty(self):
        settings = BaseAppSettings(admin_user_ids="abc,def")
        assert settings.admin_ids == set()

    def test_admin_ids_empty_tokens_ignored(self):
        settings = BaseAppSettings(admin_user_ids="100,,200,")
        assert settings.admin_ids == {100, 200}

    def test_s3_enabled_true(self):
        settings = BaseAppSettings(s3_endpoint_url="http://minio.local:9000")
        assert settings.s3_enabled is True

    def test_s3_enabled_false(self):
        settings = BaseAppSettings(s3_endpoint_url="")
        assert settings.s3_enabled is False

    def test_env_var_override(self):
        with patch.dict(os.environ, {"EMBEDDING_MODEL": "all-mpnet-base-v2"}):
            settings = BaseAppSettings()
            assert settings.embedding_model == "all-mpnet-base-v2"

    def test_subclass_adds_fields(self):
        class AppSettings(BaseAppSettings):
            my_custom_field: str = "default"

        settings = AppSettings()
        assert settings.my_custom_field == "default"

    def test_subclass_inherits_base_fields(self):
        class AppSettings(BaseAppSettings):
            extra: str = "x"

        settings = AppSettings(admin_user_ids="999")
        assert 999 in settings.admin_ids

    def test_log_level_default(self):
        settings = BaseAppSettings()
        assert settings.log_level == "INFO"

    def test_llm_chain_default_is_valid_json(self):
        import json
        settings = BaseAppSettings()
        chain = json.loads(settings.llm_chain)
        assert isinstance(chain, list)
        assert len(chain) > 0
        assert "provider" in chain[0]
