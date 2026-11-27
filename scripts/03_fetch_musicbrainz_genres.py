"""Save MusicBrainz genre names or a CSV of genres and their aliases."""

import argparse
import ast
import csv
import re
import sqlite3
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.error import URLError
from urllib.request import Request, urlopen

from bs4 import BeautifulSoup

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = PROJECT_ROOT / "data" / "reference" / "musicbrainz_genres.txt"
ALIAS_OUTPUT_PATH = OUTPUT_PATH.with_name("musicbrainz_genre_aliases.csv")
MUSICBRAINZ_URL = "https://musicbrainz.org"
GENRE_API_URL = f"{MUSICBRAINZ_URL}/ws/2/genre/all?fmt=txt"
GENRE_LIST_URL = f"{MUSICBRAINZ_URL}/genres"
PAGE_REQUEST_DELAY = 2


def fetch_text(url: str, content_type: str) -> str:
    request = Request(url, headers={
        "User-Agent": "Data_Project/0.1 (Music4All-Onion local analysis)",
        "Accept": content_type,
        "Accept-Language": "en",
    })
    with urlopen(request, timeout=20) as response:
        return response.read().decode("utf-8-sig")


def fetch_genre_entries() -> dict[str, str]:
    page = BeautifulSoup(fetch_text(GENRE_LIST_URL, "text/html"), "html.parser")
    genre_path = re.compile(r"^/genre/[0-9a-f-]{36}$")
    genres = {}
    for link in page.find_all("a", href=genre_path):
        name = link.get_text().strip()
        if name:
            mbid = link["href"].rsplit("/", 1)[-1]
            genres[mbid] = name

    validate_genre_names(genres.values(), GENRE_LIST_URL)
    return genres


def validate_genre_names(names: Iterable[str], source_url: str) -> None:
    comparison_names = {name.casefold() for name in names}
    required_names = {"rock", "alternative rock", "hip hop"}
    if len(comparison_names) < 100 or not required_names <= comparison_names:
        raise ValueError(f"Expected a MusicBrainz genre list from {source_url}.")


def fetch_genre_names() -> tuple[list[str], str]:
    source_url = GENRE_API_URL
    try:
        raw_names = fetch_text(source_url, "text/plain").splitlines()
    except (URLError, TimeoutError) as exc:
        print(f"MusicBrainz API unavailable: {exc}. Trying the official genre list page.")
        source_url = GENRE_LIST_URL
        raw_names = fetch_genre_entries().values()

    names = list(dict.fromkeys(name.strip() for name in raw_names if name.strip()))
    validate_genre_names(names, source_url)
    return names, source_url


def save_genre_names() -> None:
    if OUTPUT_PATH.exists():
        print(f"Existing MusicBrainz genre list preserved: {OUTPUT_PATH}")
        return

    names, source_url = fetch_genre_names()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        with OUTPUT_PATH.open("x", encoding="utf-8", newline="\n") as output:
            output.write("\n".join(names) + "\n")
    except FileExistsError:
        print(f"Existing MusicBrainz genre list preserved: {OUTPUT_PATH}")
    else:
        print(f"Saved {len(names):,} MusicBrainz genre names from {source_url}")
        print(OUTPUT_PATH)


def fetch_aliases(mbid: str) -> list[str]:
    url = f"{MUSICBRAINZ_URL}/genre/{mbid}/aliases"
    page = BeautifulSoup(fetch_text(url, "text/html"), "html.parser")
    for table in page.find_all("table"):
        rows = table.find_all("tr")
        if not rows:
            continue

        headers = [cell.get_text(strip=True).casefold() for cell in rows[0].find_all("th")]
        if "alias" not in headers:
            continue

        alias_index = headers.index("alias")
        aliases = []
        for row in rows[1:]:
            cells = row.find_all("td", recursive=False)
            if alias_index < len(cells):
                alias = cells[alias_index].get_text().strip()
                if alias:
                    aliases.append(alias)
        return list(dict.fromkeys(aliases))

    page_text = " ".join(page.get_text(" ", strip=True).split()).casefold()
    if "no aliases" in page_text:
        return []
    raise ValueError(f"Could not identify an alias table or empty alias message at {url}")


def save_alias_csv(genres: dict[str, str], aliases_by_mbid: dict[str, list[str]]) -> None:
    # Publish the CSV only after all rows have been written.
    with NamedTemporaryFile(
        mode="w", encoding="utf-8-sig", newline="", delete=False,
        dir=ALIAS_OUTPUT_PATH.parent, suffix=".tmp",
    ) as output:
        staged_path = Path(output.name)
        try:
            writer = csv.writer(output)
            writer.writerow(("genre", "aliases"))
            writer.writerows(
                (name, repr(aliases_by_mbid[mbid])) for mbid, name in genres.items()
            )
            output.close()
            # Keep a CSV that another run has already published.
            if ALIAS_OUTPUT_PATH.exists():
                print(f"Existing MusicBrainz alias CSV preserved: {ALIAS_OUTPUT_PATH}")
                return
            try:
                staged_path.rename(ALIAS_OUTPUT_PATH)
            except FileExistsError:
                print(f"Existing MusicBrainz alias CSV preserved: {ALIAS_OUTPUT_PATH}")
            else:
                print(f"Saved {len(genres):,} genres to {ALIAS_OUTPUT_PATH}")
        finally:
            output.close()
            staged_path.unlink(missing_ok=True)


def save_genre_aliases() -> None:
    if ALIAS_OUTPUT_PATH.exists():
        print(f"Existing MusicBrainz alias CSV preserved: {ALIAS_OUTPUT_PATH}")
        return

    genres = fetch_genre_entries()
    ALIAS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cache_path = ALIAS_OUTPUT_PATH.with_suffix(".sqlite3")
    with closing(sqlite3.connect(cache_path)) as cache:
        cache.execute(
            "CREATE TABLE IF NOT EXISTS genre_aliases ("
            "mbid TEXT PRIMARY KEY, aliases TEXT NOT NULL)"
        )
        cached_mbids = {row[0] for row in cache.execute("SELECT mbid FROM genre_aliases")}
        pending = genres.keys() - cached_mbids
        print(f"Fetching aliases for {len(pending):,} of {len(genres):,} genres.", flush=True)
        for index, (mbid, name) in enumerate(genres.items(), start=1):
            if mbid not in pending:
                continue

            # Follow the delay published in MusicBrainz's robots.txt.
            sleep(PAGE_REQUEST_DELAY)
            try:
                aliases = fetch_aliases(mbid)
            except (URLError, TimeoutError) as exc:
                raise ValueError(f"Alias request failed for {name}: {exc}") from exc
            with cache:
                cache.execute(
                    "INSERT OR IGNORE INTO genre_aliases (mbid, aliases) VALUES (?, ?)",
                    (mbid, repr(aliases)),
                )
            if index % 50 == 0 or index == len(genres):
                print(f"Processed {index:,}/{len(genres):,} genres.", flush=True)

        aliases_by_mbid = {
            mbid: ast.literal_eval(alias_text)
            for mbid, alias_text in cache.execute("SELECT mbid, aliases FROM genre_aliases")
            if mbid in genres
        }

    save_alias_csv(genres, aliases_by_mbid)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aliases", action="store_true", help="Fetch and save genre aliases.")
    args = parser.parse_args()
    if args.aliases:
        try:
            save_genre_aliases()
        except (URLError, TimeoutError, ValueError, KeyboardInterrupt) as exc:
            message = str(exc) or "Interrupted."
            parser.exit(1, f"{message} Run --aliases again to resume.\n")
    else:
        save_genre_names()


if __name__ == "__main__":
    main()
