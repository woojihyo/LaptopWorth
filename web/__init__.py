"""Flask application factory for LaptopWorth."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def create_app(test_config: dict | None = None):
    from flask import Flask, jsonify, render_template, request
    from werkzeug.exceptions import HTTPException

    from web.routes import web_blueprint

    app = Flask(
        __name__,
        template_folder=str(PROJECT_ROOT / "templates"),
        static_folder=str(PROJECT_ROOT / "static"),
        static_url_path="/static",
    )
    app.config.from_mapping(
        MAX_CONTENT_LENGTH=64 * 1024,
        JSON_AS_ASCII=False,
        TESTING=False,
        PROPAGATE_EXCEPTIONS=False,
    )
    if test_config:
        app.config.update(test_config)
    app.register_blueprint(web_blueprint)

    @app.after_request
    def set_security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; "
            "base-uri 'self'; "
            "connect-src 'self'; "
            "font-src 'self'; "
            "form-action 'self'; "
            "frame-ancestors 'none'; "
            "img-src 'self' data:; "
            "object-src 'none'; "
            "script-src 'self'; "
            "style-src 'self'",
        )
        return response

    @app.errorhandler(HTTPException)
    def handle_http_error(error: HTTPException):
        status = error.code or 500
        if request.path.startswith("/api/"):
            message = {
                400: "요청 형식을 확인해 주세요.",
                404: "요청한 주소를 찾을 수 없습니다.",
                405: "지원하지 않는 요청 방식입니다.",
                413: "요청 내용이 허용 크기를 초과했습니다.",
            }.get(status, "요청을 처리할 수 없습니다.")
            return jsonify(
                {
                    "ok": False,
                    "error": {"code": f"HTTP_{status}", "message_ko": message},
                }
            ), status
        return render_template(
            "error.html",
            status=status,
            message="요청한 페이지를 찾을 수 없습니다."
            if status == 404
            else "요청을 처리할 수 없습니다.",
        ), status

    @app.errorhandler(500)
    def handle_internal_error(_error):
        if request.path.startswith("/api/"):
            return jsonify(
                {
                    "ok": False,
                    "error": {
                        "code": "INTERNAL_ERROR",
                        "message_ko": "요청 처리 중 오류가 발생했습니다. 입력을 바꾸어 다시 시도해 주세요.",
                    },
                }
            ), 500
        return render_template(
            "error.html",
            status=500,
            message="요청 처리 중 오류가 발생했습니다. 잠시 후 다시 시도해 주세요.",
        ), 500

    return app
