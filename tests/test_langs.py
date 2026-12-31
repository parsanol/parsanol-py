"""The language-pack door (`parsanol.langs`): a small real pack fixture.

The fixture `tests/fixtures/langpack/` is a partial pack built from the
parsanol/grammars registry by `tools/pack/build_pack.py` over 10
languages: deep flavors (json, toml, lua, ini), deep ANTLR units
(bibtex -> bibcode/bibtex, abnf), closure gaps (yaml, tea, docker), the
_pygments duplicate port of yaml (extension-collision resolution),
literal filenames (Dockerfile, .editorconfig, Pipfile.lock) and glob
patterns (Dockerfile.*).
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from parsanol import PargArtifact, _ffi, langs
from parsanol.artifact import ParseFailed

pytestmark = pytest.mark.skipif(
    not _ffi.packed_available(),
    reason='the loaded engine predates the packed artifact ABI (parsanol 1.7.0)')

FIXTURE_PACK = Path(__file__).parent / 'fixtures' / 'langpack'
FIXTURE_LANGUAGES = [
    'abnf', 'bibtex', 'docker', 'ini', 'json',
    'lua', 'tea', 'toml', 'yaml', 'yaml_pygments',
]


# -- the index listing ------------------------------------------------------


def test_available_lists_the_pack_languages():
    entries = langs.available(pack=FIXTURE_PACK)
    assert [entry['id'] for entry in entries] == FIXTURE_LANGUAGES
    by_id = {entry['id']: entry for entry in entries}
    assert by_id['json']['tier'] == 'deep'
    assert by_id['yaml']['tier'] == 'gap'
    assert by_id['tea']['tier'] == 'gap'
    assert by_id['json']['title'] == 'JSON'
    assert 'yml' in by_id['yaml']['aliases']
    assert by_id['lua']['extensions'] == ['lua', 'wlua']
    assert by_id['json']['closure']['status'] == 'deep'
    assert by_id['json']['closure']['units'] == ['json']
    assert by_id['bibtex']['closure']['units'] == ['bibcode', 'bibtex']
    assert by_id['yaml']['closure']['status'] == 'gap'
    assert 'tracked gap' in by_id['yaml']['closure']['reason']


def test_index_records_honest_counts_and_provenance():
    import json as jsonlib
    index = jsonlib.loads((FIXTURE_PACK / 'index.json').read_text(encoding='utf-8'))
    assert index['kind'] == 'parsanol.language-pack'
    assert index['schema_version'] == '1.0.0'
    # 10 languages in this partial pack; the registry stays 733/556/564.
    assert index['counts']['languages'] == 10
    assert index['counts']['lite_artifacts'] == 10
    assert index['counts']['deep_artifacts'] == 10
    assert index['counts']['flavor_artifacts'] == 4
    assert index['counts']['antlr_unit_artifacts'] == 6
    assert index['counts']['registry_languages'] == 733
    assert index['counts']['registry_antlr_units'] == 556
    assert index['counts']['registry_sealed_artifacts'] == 564
    assert len(index['units']) == 556
    assert index['provenance']['partial'] == FIXTURE_LANGUAGES
    assert index['provenance']['repo'] == 'parsanol/grammars'
    assert len(index['provenance']['repo_commit']) == 40
    assert index['provenance']['inputs_sha256'].startswith('sha256:')
    # every language record carries its artifact path, checksum and
    # provenance directly
    for entry in index['languages']:
        primary = entry['primary']
        assert primary['path'].endswith('.pargc')
        assert primary['sha256'].startswith('sha256:')
        assert primary['artifact_checksum'].startswith('sha256:')
        assert primary['source_sha256'].startswith('sha256:')
        assert primary['repo_commit'] == index['provenance']['repo_commit']
        assert primary['tier'] in ('lite', 'deep', 'flavor')
        assert (FIXTURE_PACK / primary['path']).is_file()
        assert (FIXTURE_PACK / entry['lite']['path']).is_file()


def test_extension_and_filename_indexes_order_by_preference():
    import json as jsonlib
    index = jsonlib.loads((FIXTURE_PACK / 'index.json').read_text(encoding='utf-8'))
    assert index['extension_index']['yaml'] == ['yaml', 'yaml_pygments']
    assert index['extension_index']['yml'] == ['yaml', 'yaml_pygments']
    assert index['extension_index']['lua'] == ['lua']
    assert index['filename_index']['Dockerfile'] == ['docker']
    assert index['filename_index']['Containerfile'] == ['docker']
    assert index['filename_index']['Pipfile.lock'] == ['json']
    assert index['filename_index']['.editorconfig'] == ['ini']


# -- selection --------------------------------------------------------------


def test_open_default_picks_the_primary_artifact():
    assert langs.artifact_info('json', pack=FIXTURE_PACK)['path'] == 'deep/json.pargc'
    assert langs.artifact_info('json', pack=FIXTURE_PACK)['tier'] == 'flavor'
    assert langs.artifact_info('toml', pack=FIXTURE_PACK)['path'] == 'deep/toml.pargc'
    assert langs.artifact_info('lua', pack=FIXTURE_PACK)['path'] == 'deep/lua.pargc'
    # ini is a closure gap, but it has a hand-written deep flavor: the
    # flavor is the primary artifact
    assert langs.artifact_info('ini', pack=FIXTURE_PACK)['path'] == 'deep/ini.pargc'
    assert langs.artifact_info('ini', pack=FIXTURE_PACK)['tier'] == 'flavor'
    assert langs.artifact_info('ini', pack=FIXTURE_PACK)['tier'] != 'lite'
    # bibtex maps to two units; the higher-evidence one (bibcode) is primary
    assert langs.artifact_info('bibtex', pack=FIXTURE_PACK)['path'] == 'deep/bibcode.pargc'
    assert langs.artifact_info('bibtex', pack=FIXTURE_PACK)['tier'] == 'deep'
    assert langs.artifact_info('abnf', pack=FIXTURE_PACK)['path'] == 'deep/abnf.pargc'
    # a closure gap has no deep grammar: the lite tokenizer is the primary
    assert langs.artifact_info('yaml', pack=FIXTURE_PACK)['path'] == 'lite/yaml.pargc'
    assert langs.artifact_info('yaml', pack=FIXTURE_PACK)['tier'] == 'lite'
    assert langs.artifact_info('tea', pack=FIXTURE_PACK)['path'] == 'lite/tea.pargc'


def test_open_returns_a_loaded_packed_artifact():
    artifact = langs.open('json', pack=FIXTURE_PACK)
    assert isinstance(artifact, PargArtifact)
    assert artifact.is_packed
    assert artifact.default_entry == 'main'


def test_tier_lite_returns_the_tokenizer():
    info = langs.artifact_info('lua', tier='lite', pack=FIXTURE_PACK)
    assert info['path'] == 'lite/lua.pargc'
    artifact = langs.open('lua', tier='lite', pack=FIXTURE_PACK)
    assert artifact.is_packed
    assert artifact.parse('local x = 1\n') is not None


def test_tier_deep_on_a_closure_gap_raises():
    with pytest.raises(langs.LangPackError, match='closure gap'):
        langs.open('yaml', tier='deep', pack=FIXTURE_PACK)


def test_unit_selects_one_deep_unit_of_the_language():
    info = langs.artifact_info('json', unit='json_antlr', pack=FIXTURE_PACK)
    assert info['path'] == 'deep/json_antlr.pargc'
    artifact = langs.open('json', unit='json_antlr', pack=FIXTURE_PACK)
    assert artifact.parse('{"a": [1, 2]}') is not None
    with pytest.raises(ParseFailed):
        artifact.parse('{')
    # the non-primary unit of a multi-unit language
    assert langs.artifact_info('bibtex', unit='bibtex', pack=FIXTURE_PACK)['path'] == 'deep/bibtex.pargc'
    assert langs.open('bibtex', unit='bibtex', pack=FIXTURE_PACK).is_packed
    assert langs.open('lua', unit='lua_antlr', pack=FIXTURE_PACK).is_packed
    with pytest.raises(langs.LangPackError, match='no deep unit'):
        langs.open('bibtex', unit='no_such_unit', pack=FIXTURE_PACK)
    with pytest.raises(langs.LangPackError, match='no deep unit'):
        langs.open('yaml', unit='yaml', pack=FIXTURE_PACK)


def test_tier_and_unit_arguments_validate():
    with pytest.raises(ValueError, match='tier must be'):
        langs.open('json', tier='bogus', pack=FIXTURE_PACK)
    with pytest.raises(langs.LangPackError, match='no hand-written flavor'):
        langs.open('abnf', tier='flavor', pack=FIXTURE_PACK)
    flavor = langs.open('json', tier='flavor', pack=FIXTURE_PACK)
    assert flavor.parse('{"a": 1}') is not None


def test_aliases_resolve_to_their_language():
    assert langs.get('yml', pack=FIXTURE_PACK)['id'] == 'yaml'
    assert langs.get('dockerfile', pack=FIXTURE_PACK)['id'] == 'docker'
    assert langs.get('containerfile', pack=FIXTURE_PACK)['id'] == 'docker'
    assert langs.open('yml', pack=FIXTURE_PACK).is_packed
    with pytest.raises(langs.UnknownLanguageError):
        langs.open('cobol', pack=FIXTURE_PACK)


# -- parse / reject smoke over the top fixture languages -------------------


@pytest.mark.parametrize('language,valid,invalid', [
    ('json', '{"a": [1, 2]}', '{'),
    ('toml', 'a = 1\n[b]\nc = "x"\n', 'a = '),
    ('ini', '[section]\nkey=value', '[section'),
    ('lua', 'local x = 1\nprint(x)\n', '$$$'),
    ('abnf', 'rule = ALPHA\n', '$$$'),
    ('bibtex', '1974AJ.....79..819H\n', '$$$'),
])
def test_primary_artifact_parses_valid_and_rejects_invalid(language, valid, invalid):
    artifact = langs.open(language, pack=FIXTURE_PACK)
    assert artifact.parse(valid) is not None
    with pytest.raises(ParseFailed):
        artifact.parse(invalid)


# -- path lookup ------------------------------------------------------------


@pytest.mark.parametrize('path,language', [
    ('foo.lua', 'lua'),
    ('src/pkg/foo.lua', 'lua'),
    ('FOO.LUA', 'lua'),
    ('data.json', 'json'),
    ('config.yaml', 'yaml'),
    ('config.yml', 'yaml'),
    ('pyproject.toml', 'toml'),
    ('setup.ini', 'ini'),
    ('Dockerfile', 'docker'),
    ('src/Dockerfile', 'docker'),
    ('Dockerfile.prod', 'docker'),
    ('.editorconfig', 'ini'),
    ('Pipfile.lock', 'json'),
    ('refs.bib', 'bibtex'),
])
def test_open_for_path_resolves_extension_filename_and_glob(path, language):
    assert langs.resolve_path(path, pack=FIXTURE_PACK) == language
    assert langs.open_for_path(path, pack=FIXTURE_PACK).is_packed


def test_open_for_path_prefers_the_canonical_language():
    assert langs.candidates_for_path('config.yaml', pack=FIXTURE_PACK) == [
        'yaml', 'yaml_pygments']
    assert langs.resolve_path('config.yaml', pack=FIXTURE_PACK) == 'yaml'
    assert langs.open_for_path('config.yaml', pack=FIXTURE_PACK).is_packed


def test_open_for_path_unknown_extension_raises():
    with pytest.raises(langs.UnknownPathError, match='unknown.xyz'):
        langs.open_for_path('file.unknown.xyz', pack=FIXTURE_PACK)
    with pytest.raises(langs.UnknownPathError):
        langs.open_for_path('README', pack=FIXTURE_PACK)


def test_open_for_path_with_windows_separators():
    assert langs.resolve_path('C:\\src\\pkg\\foo.lua', pack=FIXTURE_PACK) == 'lua'


def test_available_accepts_the_index_file_path_as_well():
    entries = langs.available(pack=FIXTURE_PACK / 'index.json')
    assert [entry['id'] for entry in entries] == FIXTURE_LANGUAGES
    assert langs.open('json', pack=FIXTURE_PACK / 'index.json').is_packed


# -- pack location, integrity, and the lazy package attribute ---------------


def test_pack_location_falls_back_to_the_environment(monkeypatch):
    monkeypatch.delenv(langs.PACK_ENV, raising=False)
    with pytest.raises(langs.NoPackError, match='PARSANOL_LANGPACK'):
        langs.available()
    monkeypatch.setenv(langs.PACK_ENV, str(FIXTURE_PACK))
    assert [entry['id'] for entry in langs.available()] == FIXTURE_LANGUAGES
    assert langs.open('json').is_packed
    assert langs.open_for_path('foo.lua').is_packed


def test_missing_pack_directory_raises_no_pack(tmp_path):
    with pytest.raises(langs.NoPackError, match='no language pack index'):
        langs.available(pack=tmp_path / 'nowhere')


def test_tampered_artifact_is_refused(tmp_path):
    copy = tmp_path / 'pack'
    shutil.copytree(FIXTURE_PACK, copy)
    target = copy / 'deep' / 'json.pargc'
    data = bytearray(target.read_bytes())
    data[-1] ^= 0x01
    target.write_bytes(bytes(data))
    with pytest.raises(langs.ArtifactIntegrityError, match='checksum mismatch'):
        langs.open('json', pack=copy)


def test_missing_artifact_file_names_the_rebuild(tmp_path):
    copy = tmp_path / 'pack'
    shutil.copytree(FIXTURE_PACK, copy)
    (copy / 'deep' / 'json.pargc').unlink()
    with pytest.raises(langs.LangPackError, match='build_pack.py'):
        langs.open('json', pack=copy)


def test_a_non_pack_index_is_refused(tmp_path):
    bad = tmp_path / 'index.json'
    bad.write_text('{"kind": "something-else"}', encoding='utf-8')
    with pytest.raises(langs.LangPackError, match='not a parsanol language pack'):
        langs.available(pack=bad)


def test_langs_is_the_package_attribute():
    import parsanol
    assert parsanol.langs is langs
    assert callable(langs.open)
