from database.db import engine

from database.schema.numerical import Base


Base.metadata.create_all(bind=engine)


print("Tables created successfully!")