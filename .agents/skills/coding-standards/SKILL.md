---
name: coding-standards
description: Coding standards, database guidelines, and frontend animation practices for the SmartAttend Python/Flask/JS workspace.
origin: ECC
---

# SmartAttend Coding Standards & Best Practices

This guide outlines the development standards and architectural practices tailored for the SmartAttend codebase. 

---

## 🐍 Python & Flask Guidelines

### 1. Naming Conventions
*   **Functions & Variables**: Use `snake_case`. Keep names descriptive:
    ```python
    # ✅ Recommended
    student_attendance_records = get_attendance_by_class(class_id)
    is_curfew_breached = check_student_curfew(student_id)

    # ❌ Avoid
    rec = get_att(c_id)
    curfew_flag = check_cf(s_id)
    ```
*   **Classes**: Use `PascalCase`.

### 2. Error Handling & Logging
*   Always wrap hardware communication, database calls, and network requests in `try-except` blocks.
*   Log detailed warnings to `app.logger` instead of silent pass:
    ```python
    try:
        db.execute_query("SELECT 1")
    except mysql.connector.Error as err:
        app.logger.error(f"Database query failed: {err}")
        return jsonify({"success": False, "error": "Internal database socket error"}), 500
    ```

### 3. Database Parameterization
*   Never string-format or concatenate user inputs directly into SQL statements. Always use SQL parameter placeholders (`%s`) to prevent SQL Injection:
    ```python
    # ✅ Recommended
    db.execute_query("SELECT * FROM student WHERE email = %s", (user_email,))

    # ❌ Avoid (SQL Injection Vulnerability)
    db.execute_query(f"SELECT * FROM student WHERE email = '{user_email}'")
    ```

---

## 🎨 Frontend & Animation Guidelines

### 1. Theme Variables & Styling
*   Utilize layout styling variables defined in [layout.html](file:///c:/Users/Admin/Downloads/FinalYearProject/FaceAttendance/Face-Recognition-Based-Attendance-System/templates/layout.html) (`--bg`, `--card-bg`, `--text`, `--border`, `--glow`).
*   Keep dashboard and management cards clean, flat, and professional. Avoid 3D tilts or scroll skew effects on dashboard elements.

### 2. Snapback Parallax & Jitter Mitigation
*   When implementing Apple-style or 3D pop-out hover effects, bind `mousemove` triggers to static parent wrappers (e.g. `.login-card-wrapper`) to isolate translation changes. This completely eliminates cursor boundary shake.
*   Include key entry field focus listeners to temporarily pause hover animation while the user is typing.

### 3. Multi-Language Localization
*   Always wrap template text elements in localization-supported structures:
    ```html
    <span data-i18n="nav.dashboard">Dashboard</span>
    ```
*   In scripts, resolve translatable string keys using the globally-registered `translateText(key, defaultText)` helper.

---

## 🧪 Testing & Verification Checklist
- Run local unit tests prior to commits: `.\venv310\Scripts\python.exe tests/test_suite.py`
- Verify parameterization on all new SQL commands.
- Confirm input boundary focus disables tilt animations on interactive cards.