CREATE TABLE event_types (
    type_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE
);
CREATE TABLE cells (
    cell INTEGER PRIMARY KEY,
    ghi REAL NOT NULL CHECK(ghi >= 0),
    wind_speed_100m REAL NOT NULL CHECK(wind_speed_100m >= 0),
    n_ghi INTEGER NOT NULL CHECK(n_ghi > 0),
    n_wind_speed_100m INTEGER NOT NULL CHECK(n_wind_speed_100m > 0),
    outlier INTEGER NOT NULL CHECK(outlier IN (0,1))
);
CREATE TABLE locations (
    location_id INTEGER PRIMARY KEY,
    latitude DOUBLE PRECISION NOT NULL CHECK(latitude BETWEEN -90 AND 90),
    longitude DOUBLE PRECISION NOT NULL CHECK(longitude BETWEEN -180 AND 180),
    cell INTEGER NOT NULL REFERENCES cells(cell),
    UNIQUE (latitude, longitude)
);
CREATE TABLE events (
    event_id INTEGER PRIMARY KEY,
    event_date DATE NOT NULL,
    type_id INTEGER NOT NULL REFERENCES event_types(type_id),
    location_id INTEGER NOT NULL REFERENCES locations(location_id),
    description TEXT NOT NULL
);
