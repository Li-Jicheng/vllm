// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Request-side guidance handling mirrored from Python's guidance backend.

use serde_json::Value;

/// Port of Python's `has_guidance_unsupported_json_features`: llguidance does
/// not support `patternProperties`.
pub(super) fn has_unsupported_json_features(schema: &Value) -> bool {
    match schema {
        Value::Object(obj) => {
            obj.contains_key("patternProperties") || obj.values().any(has_unsupported_json_features)
        }
        Value::Array(items) => items.iter().any(has_unsupported_json_features),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn unsupported_json_features_match_python() {
        let unsupported = [
            json!({"type": "object", "patternProperties": {"^a": {}}}),
            json!({
                "type": "object",
                "properties": {
                    "x": {"type": "array", "items": {"type": "object", "patternProperties": {}}}
                }
            }),
            json!({"anyOf": [{"type": "object", "patternProperties": {"^a": {}}}]}),
        ];
        for schema in unsupported {
            assert!(has_unsupported_json_features(&schema), "{schema}");
        }

        let supported = [
            json!({"type": "object", "properties": {"x": {"type": "string"}}}),
            json!({"type": "array", "items": {"type": "integer"}}),
            json!({"type": "string", "pattern": "^a"}),
            json!(true),
        ];
        for schema in supported {
            assert!(!has_unsupported_json_features(&schema), "{schema}");
        }
    }
}
