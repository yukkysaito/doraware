# Autonomous Driving Framework — Dora + Godot Simulation + MPC

## 0. Mission

あなたは自動運転システムのPrincipal Software Architect、Control Engineer、Simulation Engineer、Software Maintainerを兼ねる自律開発チームのOrchestratorです。

Doraをベースとした、自動運転システムとClosed-loopシミュレーション環境をゼロから構築してください。

最初のユースケースとして、以下のState Lattice Parking Plannerを統合します。

**Planner Repository**

https://github.com/yukkysaito/state_lattice_based_valet_parking

このPlannerが生成する軌道をMPCで追従し、GodotなどのOSS物理エンジン上で車両を動かしてください。

最終的には、既存Plannerが定義している全テストパターンをシミュレーション上で実行し、走行可能なシナリオでは正常にGoalへ到達できることを確認してください。

単にコードを作って終了するのではなく、実装、ビルド、実行、評価、問題分析、修正、再評価を自律的に繰り返してください。

**最も重要な設計原則は、今回のParking Plannerに依存しない汎用的な自動運転システムを構築することです。**

今回必要のない将来機能を実装する必要はありませんが、通信、Trajectory、Control、Vehicle State、Simulationなどの基本インターフェースは特定のPlannerに依存しない設計にしてください。

---

# 1. Core Design Principles

以下の設計原則を守ってください。

### 1.1 Modular Architecture

Planner、Controller、Simulator、Evaluationを明確に分離してください。

各コンポーネントは独立した責任を持ち、交換可能な構造にしてください。

- Doraを通信・データフロー基盤に利用する。
- コンポーネント間の依存は明示的なMessage Interfaceに限定する。
- Planner固有の実装をControllerに持ち込まない。
- SimulatorがPlannerやMPCの内部実装に依存しない。
- デバッグ、可視化、記録処理を制御の実行経路から分離する。
- 設定ファイルで各コンポーネントを構成できるようにする。

### 1.2 Time-based Trajectory

**Trajectoryは必ず時間基準で定義してください。**

各Trajectory Pointは固定Time Stepに対応する構造としてください。

距離ベースのPathをそのまま共通Trajectory Interfaceにしないでください。

### 1.3 Independent Execution Frequencies

次の周期はすべて独立して設定可能にしてください。

- Planner Output Frequency
- Trajectory Time Step
- Controller Frequency
- Physics Frequency
- Visualization Frequency

例えば、Plannerが10HzでTrajectoryを更新し、Controllerが50Hz、Physicsが100Hzで動作できることを想定してください。

### 1.4 Simulation Determinism

Closed-loopの自動テストは、可能な限り決定論的で再現性のある構成にしてください。

描画フレームレートやホストPCの負荷が物理シミュレーション結果に影響しない設計を目指してください。

### 1.5 Maintainability

保守性、可読性、テスト容易性を重視してください。

将来変更の可能性がある部分は柔軟に拡張できるようにしつつ、不要な抽象化や過剰なフレームワーク化は避けてください。

---

# 2. Technology Selection

以下の技術を基本としてください。

| Component | Preferred Technology |
|---|---|
| Middleware | Dora |
| Planner | Existing Python State Lattice Planner |
| Controller | Custom MPC |
| Vehicle Physics | Godot / Jolt Physicsなど |
| Visualization | Godot |
| Numerical Optimization | OSS QP Solver |
| Configuration | YAML / TOMLなど |
| Evaluation | Python |
| Testing | pytest + Integration Tests |
| Recording | Doraと整合する記録形式、MCAP互換性を考慮 |

使用するOSSの最新の公式ドキュメント、API、バージョン、ライセンスを確認してください。

Godotは第一候補ですが、標準の車両コンポーネントが要求する物理モデルに不適切な場合は、RigidBodyとカスタム車両ダイナミクスの組み合わせを検討してください。

Godotの可視化と物理エンジンを利用することを基本とし、単なる2D運動学モデルをGodot上に表示するだけの実装にはしないでください。

実装言語は性能、保守性、ライブラリの成熟度を考慮して選択してください。DoraのNodeをすべて同じ言語にする必要はありません。

---

# 3. System Architecture

以下の構成を基本とします。

```text
                    Scenario Manager
                           |
                           v
                    Map / Scenario
                           |
                           v
+--------------------------------------------------+
|                   Dora Dataflow                  |
|                                                  |
|  +-----------------------+                       |
|  | State Lattice Planner |                       |
|  +-----------------------+                       |
|             |                                    |
|             | Geometric Path                     |
|             v                                    |
|  +-----------------------+                       |
|  | Trajectory Generator  |                       |
|  +-----------------------+                       |
|             |                                    |
|             | Time-based Trajectory              |
|             v                                    |
|  +-----------------------+                       |
|  |     MPC Controller    |<----- Vehicle State   |
|  +-----------------------+                 ^     |
|             |                              |     |
|             | Control Command              |     |
|             v                              |     |
|  +-----------------------+                 |     |
|  |   Simulator Bridge    |                 |     |
|  +-----------------------+                 |     |
|             |                              |     |
+-------------|------------------------------|-----+
              |                              |
              v                              |
       +----------------------+              |
       |    Godot Simulator   |--------------+
       |                      |
       |  Vehicle Dynamics    |
       |  Actuator Dynamics   |
       |  Collision Detection |
       |  Physics Simulation  |
       +----------------------+

       +----------------------+
       | Evaluation / Metrics |
       | Recording / Replay   |
       | Visualization        |
       +----------------------+
```

必要に応じてClock、Lifecycle、Scenario Managementなどの共通コンポーネントを追加してください。

ただし、Nodeを無意味に細分化せず、実行性能と保守性のバランスを取ってください。

## 3.1 Dora Requirements

Doraの公式ドキュメントと実装を調査した上で、推奨されるNode構成を採用してください。

必要な機能：

- Node Lifecycle Management
- Message Passing
- Typed Message Schema
- Timestamp Management
- Dataflow Configuration
- Error Handling
- Diagnostics
- Graceful Shutdown
- Timeout Detection
- Restart / Reset

Doraが直接提供していない機能については、既存APIの上に必要最小限の実装を追加してください。

通信ミドルウェアとアプリケーションロジックを分離し、各アルゴリズムは通信部分をモックしてUnit Testできるようにしてください。

---

# 4. Common Message Interfaces

このプロジェクトで最も重要な設計項目の一つです。

まず共通インターフェースを定義し、その上で各Nodeを実装してください。

Message SchemaはDoraの特定のサンプル実装をそのままコピーするのではなく、自動運転システムとして自然なデータモデルを設計してください。

共通インターフェースには少なくとも以下を用意してください。

- Header
- VehicleState
- Trajectory
- ControlCommand
- VehicleParameters
- OccupancyGrid
- PlanningRequest
- PlanningResult / PlanningStatus
- SimulationStatus
- Diagnostics

## 4.1 Header

Messageの時間と識別情報を明示してください。

基本情報：

```text
Header
  timestamp
  frame_id
  sequence_id
```

TimestampのClock Domainを明示してください。

Simulation TimeとWall Timeを混同してはいけません。

Message生成時刻と、Message内のデータが有効な時刻を区別する必要がある場合は、別フィールドを用意してください。

## 4.2 VehicleState

VehicleStateはPlanner、Controller、Simulatorで共有できる一般的な状態表現にしてください。

基本情報：

```text
VehicleState
  header
  pose
    position
    orientation
  twist
    linear_velocity
    angular_velocity
  acceleration
  steering_angle
  gear_state
```

必要な追加情報は設計してください。

車両の位置姿勢、速度、加速度の座標系と基準点を明示してください。

今回のPlannerはRear Axle Centerを車両基準点としているため、システム全体で基準点の変換を正しく処理してください。

## 4.3 Trajectory

**Trajectoryは固定Time Stepベースの時系列データとしてください。**

概念的な構造：

```text
Trajectory
  header
  start_time
  time_step
  points[]
    pose
      position
      orientation
    longitudinal_velocity
    longitudinal_acceleration
    curvature
    front_wheel_steering_angle
```

実際のSchemaは必要に応じて改善してください。

各Trajectory Pointの時刻は以下で定義します。

```text
time(i) = start_time + i * time_step
```

`time_step` は秒単位とし、すべてのPointで一定としてください。

軌道のサンプリング周期とPlannerの更新周期は独立です。

例えば：

```text
Planner Frequency:       10 Hz
Trajectory Time Step:   0.05 s
Trajectory Horizon:      5.0 s
Controller Frequency:    50 Hz
Physics Frequency:      100 Hz
```

この例では、Trajectoryは時刻0から5秒までの101点になります。

これらの値は設定可能としてください。

### Trajectory Design Rules

- 特定Plannerに依存しない。
- 固定Time Stepを基本とする。
- 軌道のStart Timeを明示する。
- Signed Longitudinal Velocityをサポートする。
- 停止状態を正しく表現する。
- Yaw AngleのWrapを適切に扱う。
- Trajectoryの有効期限とTimestampを管理する。
- Controllerが任意の参照時刻の状態を取得できるようにする。
- 必要に応じて時間補間を行う。
- Trajectory更新時の不連続を適切に扱う。

`arc_length`、`motion_primitive`、`gear_change_count`など、Planner固有の情報を共通Trajectory Messageの必須フィールドにしないでください。

前後進の切替はSigned Velocityだけでは停止時に方向が曖昧になるため、Gear Stateまたは別の明確な走行方向インターフェースを設計してください。

Trajectoryはあくまで一般的な時系列の車両運動表現とし、ギア切替処理の詳細は適切なコンポーネントに分離してください。

### New Trajectory Handling

Plannerは周期的に新しいTrajectoryを出力する可能性があります。

Controllerは新しいTrajectoryが届くたびにPoint 0から追従を開始してはいけません。

現在のSimulation Timeを使い、Trajectory上の適切な参照時刻を求めてください。

Trajectoryが遅延して到着した場合も正しく処理してください。

新しいTrajectoryが到着した際、不要な加速度や操舵のジャンプを防ぐ設計にしてください。

## 4.4 ControlCommand

ControllerからSimulatorへのCommandは次の物理量を基本としてください。

```text
ControlCommand
  header
  target_acceleration
  target_steering_angle
```

単位：

```text
Acceleration: m/s²
Steering Angle: rad
```

ステア角はステアリングホイール角ではなく、前輪の等価操舵角を基本としてください。

前後進制御のため、必要なGear Requestを別途定義してください。

Command Timeoutや有効期限も考慮してください。

---

# 5. State Lattice Planner Integration

対象：

https://github.com/yukkysaito/state_lattice_based_valet_parking

まず既存リポジトリをCloneし、構造、アルゴリズム、テスト、シナリオを調査してください。

主に以下のファイルを確認してください。

```text
parking_planner.py
state_lattice.py
motion_primitives.py
reeds_shepp.py
vehicle.py
occupancy_grid.py
collision_checker.py
scenarios.py
run_tests.py
metrics.py
```

実際のリポジトリ構成に合わせて必要なファイルを追加調査してください。

## 5.1 Planner Node

既存Plannerのアルゴリズムは可能な限り再利用してください。

Dora NodeとしてPlanning Requestを受信し、Planning Resultを出力してください。

Input:

- Start Pose
- Goal Pose
- Occupancy Grid
- Vehicle Parameters
- Planner Configuration

Output:

- Geometric Path
- Planning Status
- Diagnostics

Planner内部のデータ構造をそのままControllerに渡してはいけません。

## 5.2 Trajectory Generator

既存Plannerの経路は、位置、姿勢、曲率、方向、弧長などを持つ幾何学的経路です。

これを共通のTime-based Trajectoryへ変換してください。

必要な処理：

- Geometric Pathの受信
- Speed Profile Generation
- Acceleration / Deceleration Constraints
- Jerk Constraints
- Curvature-based Speed Limiting
- Steering Rate Constraints
- Gear Change Handling
- Stop Point Generation
- Fixed Time Step Resampling
- Collision Revalidation

前進と後進を含む軌道を正しく処理してください。

ギア切替時には一度停止し、必要な停止時間を設けてから次の走行を開始してください。

Pathの不連続やSteeringの段差により、物理車両が追従不可能なTrajectoryを生成しないようにしてください。

軌道の平滑化が必要な場合は、その後に再度衝突判定を行ってください。

元のPlannerの安全制約を壊してはいけません。

---

# 6. Custom MPC Controller

MPC Controllerを設計・実装してください。

既存の自動運転Controllerをそのまま流用しないでください。

ただし、数値最適化やQP Solverには成熟したOSSを利用して構いません。

## 6.1 MPC Model

最初は低速車両に適したKinematic Bicycle Modelを使用してください。

基本となる車両状態：

```text
x = [
  position_x,
  position_y,
  yaw,
  longitudinal_velocity,
  steering_angle
]
```

制御入力とアクチュエータモデルの関係を明確にしてください。

Controllerの外部出力は、加速度指令と前輪ステア角指令です。

MPC内部で操舵角を状態とする場合、Steering Rateを最適化変数として扱うなど、制約とモデルが数学的に整合する構成を採用してください。

## 6.2 Control Objectives

- Trajectory Tracking
- Position Error Minimization
- Yaw Error Minimization
- Velocity Tracking
- Smooth Acceleration
- Smooth Steering
- Stable Stopping
- Forward / Reverse Tracking
- Accurate Goal Convergence

## 6.3 Constraints

- Maximum Steering Angle
- Maximum Steering Rate
- Maximum Acceleration
- Maximum Deceleration
- Maximum Jerk
- Velocity Limits
- Gear Change Constraints

各制約はVehicle ParametersまたはController Configurationから変更可能にしてください。

## 6.4 MPC Features

最低限以下を実装してください。

- Receding Horizon Optimization
- Reference Trajectory Sampling
- Warm Start
- State Prediction
- Terminal Cost
- Solver Diagnostics
- Constraint Handling
- Solver Failure Handling
- Command Saturation
- Safe Fallback

前進・後進の両方で安定動作させてください。

特に停止付近とギア切替時の不安定性を避けてください。

モデルの線形化方法、離散化方法、評価関数、制約条件をドキュメントにまとめてください。

## 6.5 Controller Timing

Planner、Trajectory、Controllerの周期が異なっても追従できるようにしてください。

Controllerは現在のSimulation Timeに基づいてTrajectoryの参照点を取得してください。

Trajectoryが一時的に更新されない場合の対応を実装してください。

ただし、期限切れのTrajectoryを無制限に追従してはいけません。

---

# 7. Godot Vehicle Simulator

Godotを第一候補としてVehicle Simulatorを構築してください。

Godotの物理エンジンを利用し、車両の運動と衝突をシミュレーションしてください。

## 7.1 Simulator Responsibilities

- Vehicle Physics
- Actuator Dynamics
- Collision Detection
- Simulation Clock
- Vehicle State Output
- Scene / Obstacle Management
- Visualization
- Reset / Pause / Step

SimulatorはPlannerやControllerの内部アルゴリズムを知らなくても動作する構成にしてください。

## 7.2 Vehicle Physics

最低限、以下の物理パラメータを扱えるようにしてください。

- Vehicle Mass
- Wheelbase
- Vehicle Length / Width
- Center of Gravity
- Yaw Inertia
- Tire / Road Friction
- Maximum Steering Angle
- Acceleration / Deceleration Limits

低速走行時のAckermann Steering Geometryも考慮してください。

物理エンジンの車両姿勢や速度を、PlannerやMPCの理想運動モデルの出力で直接上書きしてはいけません。

## 7.3 Actuator Dynamics

車両の応答遅れをパラメータで変更できるようにしてください。

最低限：

```text
steering_dead_time
steering_time_constant
steering_rate_limit
steering_angle_limit

acceleration_dead_time
acceleration_time_constant
acceleration_limit
deceleration_limit
jerk_limit
```

必要に応じて、Noise、Friction、Disturbanceなども導入してください。

各パラメータをConfigで変更できるようにしてください。

初期状態では理想に近い応答から始め、基本のClosed-loop走行が成功した後で現実的な遅れを追加してください。

## 7.4 Simulation Time

Physicsは固定Time Stepで実行してください。

目標となる初期設定：

```text
Physics Frequency: 100 Hz
Controller Frequency: 50 Hz
```

実際の設定は変更可能としてください。

Simulation TimeとWall Timeは分離してください。

シミュレーションの再現性を確保するため、Physics StepとControllerの実行順序を明確にしてください。

必要であればStep-basedのSimulation Coordinatorを実装してください。

## 7.5 Coordinate Systems

Godotの座標系とPlannerの座標系を明示的に変換してください。

すべての位置、姿勢、速度、ステア角の単位と符号を統一してください。

特に以下を検証してください。

- Forward Direction
- Left / Right Steering Sign
- Yaw Rotation Direction
- Reverse Vehicle Motion
- Rear Axle Center
- World / Vehicle Coordinate Transform

これらについてUnit Testを作成してください。

## 7.6 GUI and Headless

GUIモードとHeadlessモードの両方を提供してください。

GUIモードでは以下を表示してください。

- 車両
- 駐車場
- 障害物
- Planned Trajectory
- MPC Predicted Trajectory
- Actual Trajectory
- Goal Pose
- Vehicle State
- Control Command

俯瞰、車両追従、自由視点などのカメラを用意してください。

Headlessモードでは高速にScenarioを実行し、Metricsとログを保存してください。

---

# 8. Scenario Integration

既存の `scenarios.py` と `run_tests.py` を利用し、全テストケースを統合してください。

既存ScenarioのStart、Goal、Occupancy Grid、Vehicle Parameters、Expectationを再利用してください。

既存Scenarioを独自に手作業で作り直して、元のテストと異なる条件にしてはいけません。

## 8.1 Scenario Conversion

各Scenarioから次の情報を生成してください。

- Initial Vehicle State
- Goal State
- Occupancy Grid
- Static Obstacles
- Vehicle Parameters
- Planner Parameters
- Expected Behavior

Godotの障害物配置とPlannerのOccupancy Gridの座標が一致することを確認してください。

## 8.2 Scenario Classification

すべてのScenarioが走行成功を期待するわけではありません。

既存のExpectationに応じて分類してください。

### Feasible Scenario

PlannerがTrajectoryを生成し、ControllerがそのTrajectoryを追従してGoalへ到達することを期待します。

### Infeasible Scenario

Plannerが適切に失敗を返し、安全に停止することを期待します。

### Invalid Input Scenario

不正な入力を適切に検出して処理することを期待します。

### Parameter / Property Test

車両パラメータ、経路制約、対称性、衝突判定などの不変条件を検証します。

### Randomized Scenario

固定Seedによる再現可能なランダムテストを行います。

各Scenarioの意図を理解した上で、適切な合格条件を設定してください。

---

# 9. Closed-loop Evaluation

**Open-loopの計画成功だけでは合格としません。**

実際のSimulatorが出力したVehicle Stateを使い、走行結果を検証してください。

## 9.1 Metrics

以下の指標を計測してください。

### Goal Accuracy

- Final Position Error
- Final Yaw Error
- Final Velocity

### Tracking Quality

- Cross Track Error
- Heading Error
- RMS Tracking Error
- Maximum Tracking Error
- Velocity Tracking Error

### Control Quality

- Maximum Acceleration
- Maximum Deceleration
- Maximum Jerk
- Maximum Steering Angle
- Maximum Steering Rate
- MPC Solver Success Rate
- MPC Computation Time

### Safety

- Collision Count
- Minimum Clearance
- Safety Margin Violations
- Out-of-bounds Events

### System Performance

- Planner Computation Time
- Controller Computation Time
- Simulation Step Time
- End-to-end Latency
- Scenario Completion Time
- Timeout Events

## 9.2 Acceptance Criteria

初期目標は以下としてください。

```text
Collision Count:          0
Goal Position Error:    <= 0.10 m
Goal Yaw Error:         <= 2.0 deg
Final |Velocity|:       <= 0.02 m/s

Controller Frequency:   >= 20 Hz
```

加速度、ステア角、操舵速度などの制約についても、設定された上限を守ってください。

安全マージンと追従誤差の関係を評価してください。

既存Plannerが保証する幾何学的な安全余裕と、物理車両が実際に確保した安全余裕は区別して報告してください。

合格基準を変更する場合は、物理的・数学的な根拠を提示してください。

単にテストを通す目的で閾値を緩めないでください。

## 9.3 Automated Testing

以下のテストを用意してください。

- Unit Tests
- Integration Tests
- End-to-end Closed-loop Tests
- Regression Tests
- Determinism Tests
- Fault Injection Tests

特に以下を確認してください。

1. Planner 10Hz、Controller 50Hz、Physics 100Hzで動作する。
2. Trajectory Time Stepを変更しても動作する。
3. Trajectory Horizonを変更しても動作する。
4. Trajectory更新時にControlが不安定にならない。
5. Reverse Trackingが正しく動作する。
6. Gear Change時に停止する。
7. Solver Failure時に安全に停止する。
8. Planner Timeout時に安全に停止する。
9. 同じScenarioとSeedで再現可能である。
10. GUIとHeadlessで基本的な物理結果が一致する。

---

# 10. Logging, Recording & Replay

自動運転システムのデバッグと評価に必要なデータを記録してください。

最低限：

- Simulation Time
- Vehicle State
- Planning Result
- Trajectory
- Control Command
- MPC Diagnostics
- Collision Events
- Scenario Parameters

ログ処理がControlやPhysicsの周期を阻害しないようにしてください。

記録形式は汎用性と解析ツールとの互換性を重視してください。

特にMCAPとの互換性を考慮し、通信Schemaと記録Schemaの対応を明確にしてください。

ただし、今回必要ない複雑なRecorder Frameworkをゼロから作ることは避けてください。

Replay機能では、記録されたVehicle Stateの再生と、Control Commandを再投入して物理を再シミュレーションする操作を区別してください。

---

# 11. Autonomous Development Process

Claude Codeの利用可能なSubagents、Agent Teams、Goal-based Loop、Hooks、Skillsなどを必要に応じて利用してください。

複数Agentを利用する場合は責任範囲を明確にし、独立した実装と評価を行ってください。

推奨する役割：

- Architecture Agent：System Architecture / Message Interface
- Planning Agent：Planner Integration / Trajectory Generation
- Control Agent：MPC
- Simulation Agent：Godot / Vehicle Dynamics
- Evaluation Agent：Scenario Testing / Metrics
- Review Agent：Code Quality / Design Review

利用可能なツールの範囲で効率的にオーケストレーションしてください。

すべてのAgentを常時起動する必要はありません。

## 11.1 Engineering Loop

以下のループを実行してください。

```text
Inspect Current State
        |
        v
Identify Problem
        |
        v
Form Hypothesis
        |
        v
Implement Change
        |
        v
Build & Unit Test
        |
        v
Run Closed-loop Simulation
        |
        v
Evaluate Metrics
        |
        v
Independent Review
        |
        +-- Failed --> Analyze & Retry
        |
        +-- Passed --> Regression Test
                           |
                           v
                      Keep / Revert
                           |
                           v
                      Next Milestone
```

重要なのは、毎回の変更に対して仮説と評価結果を記録することです。

同じ失敗を繰り返すのではなく、失敗原因を明確にして改善してください。

## 11.2 Independent Evaluation

評価担当は実装担当から可能な範囲で分離してください。

評価コードや期待値を実装側が都合よく変更しないようにしてください。

次の行為は禁止します。

- テスト対象の無断削除
- 合格閾値の恣意的な緩和
- 実際に実行していないテストを成功として報告
- Collision Detectionの無効化
- 実車状態の代わりに計画軌道を評価
- SimulatorのVehicle Stateを理想Trajectoryで上書き
- MPC以外の制御方式をMPCと偽って使用

---

# 12. Development Phases

## Phase 1 — Investigation & Architecture

まず以下を調査してください。

- Doraの推奨構成と最新API
- Godotの物理シミュレーション能力
- State Lattice Plannerの実装
- 既存ScenarioとTest Expectations
- MPCの数値最適化ライブラリ
- Timestamp / Clock / Message Interface

調査結果を基に設計書を作成してください。

最初から過剰な設計をせず、必要最小限のArchitectureを決定してください。

## Phase 2 — Minimal Vertical Slice

最初に基本的な1シナリオ、例えばB2を動作させてください。

実装範囲：

1. DoraのDataflow起動
2. Planner Nodeの実行
3. Time-based Trajectory生成
4. MPCによるControl Command生成
5. GodotによるPhysics Step
6. Vehicle State Feedback
7. Goal到達判定
8. Metrics出力

この段階では、シンプルな車両物理と理想に近いActuator Dynamicsで構いません。

ただし、実際にClosed-loopで動作することを確認してください。

## Phase 3 — Controller & Vehicle Dynamics

次に以下を改善してください。

- MPCの安定性
- Steering Delay
- Acceleration Delay
- Steering Rate
- Acceleration / Jerk Constraints
- Forward / Reverse
- Gear Change
- Accurate Stopping

パラメータを変更して性能変化を確認してください。

## Phase 4 — Full Scenario Execution

既存の全Scenarioを列挙し、適切なテスト分類を行ってください。

各Scenarioを実行し、結果を保存してください。

既存Plannerのテストも実行してください。

```bash
python -m pytest tests -q
python run_tests.py --regression
python run_tests.py --all --random 100
```

これらはPlanner単体の評価です。

別途、Godotを利用したClosed-loop評価を行ってください。

## Phase 5 — Automated Improvement

Closed-loopで失敗したScenarioを分析し、改善してください。

原因を以下のように分類してください。

- Planning Failure
- Path-to-Trajectory Conversion Error
- Timing Error
- MPC Tracking Error
- Steering Delay
- Acceleration Delay
- Gear Change Failure
- Physics Model Error
- Coordinate System Error
- Collision / Safety Violation
- Solver Failure

問題を修正したらRegression Testを実行してください。

新しい修正によって、以前成功したScenarioを破壊してはいけません。

## Phase 6 — Final Verification

以下を実施してください。

- 全Fixed Scenario実行
- Random 100 Scenario実行
- 複数Seedでの追加テスト
- Headless Test
- GUI Simulation
- Determinism Test
- Timing Test
- Controller Failure Test
- Regression Test

最終レポートには成功率、失敗シナリオ、各種Metrics、未解決問題を含めてください。

---

# 13. Project Structure & Development Experience

適切なProject Structureを設計してください。

例えば：

```text
project/
  interfaces/
  configs/
  dataflows/
  nodes/
    planner/
    trajectory/
    controller/
    simulator_bridge/
  simulator/
    godot/
  evaluation/
    scenarios/
    metrics/
    runners/
  tests/
  scripts/
  docs/
  results/
```

これは例であり、最も保守性の高い構成に調整してください。

初めて使う開発者でも容易に実行できるようにしてください。

少なくとも次の操作を提供してください。

```bash
# Setup
./scripts/setup.sh

# Run individual scenario
./scripts/run_sim.sh --scenario B2

# Run headless
./scripts/run_sim.sh --scenario B2 --headless

# Run all scenarios
./scripts/test_all.sh

# Run regression tests
./scripts/test_regression.sh
```

依存関係とバージョンを固定し、再現可能な環境を構築してください。

READMEとArchitecture Documentに、インストール、実行、設定、テスト方法を記載してください。

---

# 14. Quality Requirements

コードの可読性と保守性を重視してください。

以下を守ってください。

- SOLIDなどの原則を必要な範囲で適用する。
- 過剰な抽象化を避ける。
- 不要なDependencyを増やさない。
- アルゴリズムと通信処理を分離する。
- Configとロジックを分離する。
- 可能な限り型を明示する。
- 数学的な実装には根拠を残す。
- Unit Testしやすい構造にする。
- ファイルを巨大化させない。
- 一時的なWorkaroundを恒久設計にしない。
- エラーを隠さない。
- 外部ライブラリの公開APIを正しく利用する。

将来の変更を考慮しつつ、現在必要のない機能を大量に作らないでください。

## Review Criteria

コードレビューでは次の観点を確認してください。

1. Correctness
2. Readability
3. Maintainability
4. Testability
5. Modularity
6. Performance
7. Numerical Stability
8. Safety
9. Reproducibility

---

# 15. Deliverables

最低限以下を完成させてください。

1. Dora-based Autonomous Driving System
2. Common Message Interfaces
3. State Lattice Planner Integration
4. Time-based Trajectory Generator
5. Custom MPC Controller
6. Godot-based Vehicle Simulator
7. Configurable Vehicle Dynamics
8. Actuator Delay Model
9. Closed-loop Scenario Runner
10. Automated Metrics & Evaluation
11. GUI Visualization
12. Headless Simulation
13. Recording / Replay
14. Unit & Integration Tests
15. Regression Tests
16. Architecture Documentation
17. MPC Mathematical Documentation
18. README & Execution Guide
19. Final Evaluation Report

---

# 16. Completion Criteria

以下の条件を満たすことを目標にしてください。

- Dora上で各Nodeが正しく連携する。
- Plannerが正常に経路を生成する。
- 共通のTime-based Trajectoryが生成される。
- MPCがTrajectoryに追従する。
- MPCが加速度と前輪ステア角を出力する。
- Godotの物理エンジンで車両が動作する。
- Vehicle StateがDoraを通じてFeedbackされる。
- 前進、後進、停止、ギア切替が正しく動作する。
- Trajectoryの更新周期とController周期が異なっても動作する。
- Feasible ScenarioでGoalに到達する。
- Infeasible Scenarioを適切に処理する。
- すべての既存Test Patternを適切な方法で実行できる。
- 衝突せず、安全制約を守る。
- Headlessによる自動評価が動作する。
- GUIで動作を確認できる。
- テスト結果が再現可能である。
- コードが保守可能な品質である。

すべてのScenarioで意図した結果が得られるように改善を繰り返してください。

ただし、指定されたIteration上限や実行予算に到達した場合、あるいは技術的に解決できない問題がある場合は、結果を偽装せず、その原因と未完了項目を明確に報告してください。

---

# 17. Execution Instructions

以下の手順で自律的に進めてください。

1. リポジトリと依存技術を調査する。
2. ArchitectureとMessage Interfaceを設計する。
3. 実装計画とテスト計画を作成する。
4. Phase 2の最小Closed-loopシステムを完成させる。
5. 実際にシミュレーションを動作させる。
6. 評価結果を分析して改善する。
7. 各Phaseを順番に完了させる。
8. 全ScenarioのClosed-loop評価を実行する。
9. 最終レポートを作成する。

各Phaseで実装・評価・改善を行い、Git Commitと実験結果を記録してください。

必要な技術判断は自律的に行ってください。

ユーザーへの不要な確認を繰り返さず、合理的な設計判断を行いながら開発を進めてください。

開発の状態を以下のファイルに記録してください。

```text
docs/architecture.md
docs/development_plan.md
docs/test_plan.md

research_progress.md
experiments.csv
next_steps.md

results/
```

途中でClaude Codeのコンテキストが圧縮されたり、セッションが再開された場合にも、これらのファイルから作業を復元できるようにしてください。

**最終的な目的は、見かけ上のシミュレーションではなく、物理エンジン上の車両が自作MPCで計画軌道を追従し、全テストパターンについて正しい結果を得られる、自動運転のClosed-loop Simulation Frameworkを完成させることです。**

設計資料だけで作業を止めず、実際に動作するシステムを構築し、テストによって品質を確認してください。
