# Data Sources and Provenance

## Original Book-Crossing data

Dataset information:
https://grouplens.org/datasets/book-crossing/

The locally retained archive contains:

- BX-Books.csv
- BX-Book-Ratings.csv
- BX-Users.csv

Local archive size: 26,085,508 bytes.

Local archive SHA-256:

adc7b47afb47c8e29e5f0b70a9816569b3367c5588064ba7a916f16e3ef5d060

All three extracted research CSV files were verified
against the corresponding archive members.

## Possible distribution mirror

https://cdn.freecodecamp.org/project-data/books/book-crossings.zip

The local archive is consistent with the expected
archive structure and reported distribution size.

However, direct remote checksum verification returned
HTTP 403 Forbidden. The historical download origin
therefore remains unconfirmed.

## Initial processed dataset

The initial clean_data.csv used by Notebooks 01 and 02
matches the local upstream repository's processed
dataset byte for byte.

Upstream repository:
https://github.com/entbappy/End-to-End-Books-Recommender-System

## Open Library enrichment

Edition metadata:
https://openlibrary.org/data/ol_dump_editions_latest.txt.gz

Work metadata:
https://openlibrary.org/data/ol_dump_works_latest.txt.gz

Documentation:
https://openlibrary.org/developers/dumps

The latest dump URLs are mutable. Exact historical
dump versions and checksums were not recorded.

## Distribution safeguards

Raw user-level datasets and original bulk metadata
dumps are excluded from the staged repository.

The local application catalog contains full-text book
descriptions. Redistribution permissions for these
individual descriptions have not been established.

Application assets containing full-text descriptions
and other unreviewed data should not be publicly
distributed until the relevant rights are established.

The staged local application retains all 27 analytical
assets for verification and local execution.
