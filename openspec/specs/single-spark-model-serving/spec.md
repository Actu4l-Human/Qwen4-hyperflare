# single-spark-model-serving Specification

## Purpose

Prepare and serve one signed Qwen4 Hyperflare core on an NVIDIA DGX Spark.

## Requirements

### Requirement: Verified checkpoint and export
Preparation SHALL validate the pinned Unbound assets before running Ignition and record a core only after a successful export. The MTP and DFlash2 profiles SHALL maintain separate core selections.

#### Scenario: Incompatible cache entry
- **WHEN** a cached file fails digest verification
- **THEN** preparation fails without overwriting that file or replacing a prior core selection

#### Scenario: Single-lane performance profile
- **WHEN** an operator selects DFlash2 with multiple active lanes
- **THEN** the launcher rejects that configuration before export or serving

### Requirement: Private native serving
The server SHALL default to loopback port 8888, verify weights, and require an owner-only key file for wildcard binding. First-use publisher approval SHALL remain with the operator.

#### Scenario: Readiness
- **WHEN** a new native process starts
- **THEN** the launcher verifies its listener, health, model identity and chat response before reporting readiness

#### Scenario: Stop
- **WHEN** a recorded PID belongs to a different process
- **THEN** shutdown does not signal that process
