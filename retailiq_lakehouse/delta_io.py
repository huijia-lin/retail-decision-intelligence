"""Shared Delta table IO and validation for the local lakehouse."""


def require_no_rows(frame, message):
    if frame.limit(1).count():
        raise ValueError(message)


def write_delta(frame, directory):
    frame.write.format("delta").mode("errorifexists").save(str(directory))


def read_delta(spark, directory):
    return spark.read.format("delta").load(str(directory))


class PathTables:
    def __init__(self, spark, directory):
        self.spark = spark
        self.directory = directory

    def read(self, name):
        return read_delta(self.spark, self.directory / name)

    def write(self, name, frame):
        write_delta(frame, self.directory / name)


class CatalogTables:
    def __init__(self, spark, catalog, schema):
        self.spark = spark
        self.namespace = f"`{catalog}`.`{schema}`"

    def name(self, table):
        return f"{self.namespace}.`{table}`"

    def read(self, name):
        return self.spark.table(self.name(name))

    def write(self, name, frame):
        frame.write.format("delta").mode("errorifexists").saveAsTable(self.name(name))
