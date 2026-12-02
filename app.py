"""Start the LaptopWorth web application on the local machine only."""

from web import create_app


app = create_app()


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False,
        threaded=False,
    )
