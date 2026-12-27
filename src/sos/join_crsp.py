"""Join the two CRSP daily downloads into one parquet file.

    first file   parquet, 1970 to 2000
    second file  the zipped CSV as downloaded from WRDS, 1995 to 2025

The two files overlap from 1995 to 2000. We keep the first file as it is and take only the
days after it ends from the second one, so no stock-day comes from both.

Nothing is cleaned here. Repeated stock-days are still in the output; build_daily_arrays
removes them. The output is licensed CRSP data, so it is written in the cache (ignored by git).

Run once:
    python -m sos.join_crsp <first.parquet> <second_csv.zip> <joined.parquet>

Drafted with the help of Claude Code.
"""

import sys
import zipfile
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pa_csv
import pyarrow.parquet as pq


def last_day_in(parquet_path):
    """The last trading date in a CRSP parquet file."""
    days = pq.read_table(parquet_path, columns=["DlyCalDt"])["DlyCalDt"]
    return pc.max(days)


def join_crsp(first_parquet, second_zip, joined_parquet):
    """Write the joined file. Returns the number of rows taken from each file."""
    first = pq.ParquetFile(first_parquet)
    schema = first.schema_arrow          # same columns and types for both parts
    last_day = last_day_in(first_parquet)

    # Write under a temporary name, so an interrupted run never looks like a finished file.
    joined_parquet = Path(joined_parquet)
    joined_parquet.parent.mkdir(parents=True, exist_ok=True)
    unfinished = joined_parquet.with_suffix(".unfinished")

    rows_first, rows_second = 0, 0
    with pq.ParquetWriter(unfinished, schema, compression="zstd") as writer:
        for batch in first.iter_batches(batch_size=1_000_000):
            writer.write_batch(batch)
            rows_first += batch.num_rows

        # The CSV is too big for memory, so it is read from the zip piece by piece.
        # Only empty fields count as missing. CRSP also writes "N/A" as a real code
        # (for example on delisting rows), and it has to stay text as in the first file.
        with zipfile.ZipFile(second_zip) as archive:
            csv_name = archive.namelist()[0]
            with archive.open(csv_name) as csv_file:
                reader = pa_csv.open_csv(
                    csv_file,
                    read_options=pa_csv.ReadOptions(block_size=64 * 1024 * 1024),
                    convert_options=pa_csv.ConvertOptions(
                        include_columns=schema.names,
                        column_types={field.name: field.type for field in schema},
                        null_values=[""],
                        strings_can_be_null=True,
                    ),
                )
                for batch in reader:
                    new_days = batch.filter(pc.greater(batch["DlyCalDt"], last_day))
                    if new_days.num_rows > 0:
                        table = pa.Table.from_batches([new_days]).cast(schema)
                        writer.write_table(table)
                        rows_second += new_days.num_rows

    unfinished.replace(joined_parquet)
    return {"last_day_of_first_file": str(last_day), "rows_first": rows_first,
            "rows_second": rows_second}


if __name__ == "__main__":
    print(join_crsp(sys.argv[1], sys.argv[2], sys.argv[3]))
