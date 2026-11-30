from datetime import timedelta
from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float64, Int64

order = Entity(name="order", join_keys=["OrderID"])                  # the entity features are keyed by
source = FileSource(path="data/order_features.parquet",              # offline store file
                    timestamp_field="event_timestamp",               # event time used for point-in-time joins
                    created_timestamp_column="created")              # tie-breaker for duplicate events
order_features = FeatureView(
    name="order_features", entities=[order], ttl=timedelta(days=3650), source=source,
    schema=[Field(name="Quantity", dtype=Int64), Field(name="UnitPrice", dtype=Float64),
            Field(name="ItemsInCart", dtype=Int64), Field(name="QtyToCartRatio", dtype=Float64),
            Field(name="CustomerOrderSeq", dtype=Int64), Field(name="DaysSinceFirstOrder", dtype=Int64),
            Field(name="HasCoupon", dtype=Int64), Field(name="IsWeekend", dtype=Int64)])
