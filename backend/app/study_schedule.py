"""Deterministic consistency checks for experimental study plans."""

from itertools import combinations
import re
from typing import Literal

from pydantic import Field

from app.research_tools import StrictArguments


class StudyBlock(StrictArguments):
    start_week: int = Field(ge=1)
    duration_weeks: int = Field(ge=1)
    arm: str = Field(min_length=1)
    topic: str = Field(min_length=1)


class AssessmentSlot(StrictArguments):
    sequence: int = Field(ge=1)
    block_start_week: int = Field(ge=1)
    kind: Literal["immediate", "delayed"]
    day: int = Field(ge=0)
    start_minute: int = Field(ge=0, lt=1440)
    duration_minutes: int = Field(gt=0, le=1440)


def assessment_event_days(schedule, immediate_offset):
    expected = {}
    for sequence, blocks in enumerate(schedule.sequences, 1):
        last_week_by_topic = {}
        for block in sorted(blocks, key=lambda block: block.start_week):
            last_week_by_topic[_label(block.topic)] = block.start_week
        for block in blocks:
            week = block.start_week
            day = 7 * (week - 1 + block.duration_weeks)
            if immediate_offset is not None:
                expected[sequence, week, "immediate"] = day + immediate_offset
            if schedule.assessment_anchor == "course_end":
                if week + block.duration_weeks - 1 == schedule.intervention_end_week:
                    expected[sequence, week, "delayed"] = schedule.course_delayed_day()
            elif schedule.assessment_anchor == "block_end" or week == last_week_by_topic[_label(block.topic)]:
                expected[sequence, week, "delayed"] = day + schedule.primary_delay_days
    return expected


def align_assessment_days(schedule, slots, immediate_offset):
    """Correct dates only when the supplied slots already identify every expected event."""
    expected = assessment_event_days(schedule, immediate_offset)
    keys = [(slot.sequence, slot.block_start_week, slot.kind) for slot in slots]
    if len(keys) != len(expected) or set(keys) != expected.keys():
        return slots
    return [slot.model_copy(update={"day": expected[key]}) for key, slot in zip(keys, slots)]


def assessment_calendar_findings(schedule, slots, immediate_offset):
    """Validate every potential assessment, including probes sampled after registration."""
    expected = assessment_event_days(schedule, immediate_offset)
    actual = {(slot.sequence, slot.block_start_week, slot.kind): slot.day for slot in slots}
    findings = []
    if len(actual) != len(slots) or actual.keys() != expected.keys():
        findings.append("assessment_calendar_coverage_invalid")
    if any(actual[key] != expected[key] for key in actual.keys() & expected.keys()):
        findings.append("assessment_calendar_offset_invalid")
    if any(slot.start_minute + slot.duration_minutes > 1440 for slot in slots):
        findings.append("assessment_calendar_slot_invalid")
    for left, right in combinations(slots, 2):
        if (left.sequence == right.sequence and left.day == right.day
            and max(left.start_minute, right.start_minute)
            < min(left.start_minute + left.duration_minutes, right.start_minute + right.duration_minutes)):
            findings.append("delayed_and_immediate_assessments_overlap" if left.kind != right.kind
                            else "assessment_calendar_same_kind_overlap")
            break
    return findings


class ConfirmatoryAnalysis(StrictArguments):
    assignment_unit: str = Field(min_length=1)
    contrast_scope: Literal["within_sequence", "across_sequences", "parallel_groups"]
    included_arms: list[str] = Field(min_length=2, max_length=2)
    selection_rule: Literal["fixed", "prespecified_error_control", "outcome_dependent"]
    error_control: str | None = None
    minimum_units_per_arm: int | None = Field(default=None, ge=1)
    variance_basis: str | None = None
    decision_threshold_basis: str | None = None


class StudySchedule(StrictArguments):
    intervention_start_week: int = Field(ge=1)
    intervention_end_week: int = Field(ge=1)
    primary_arms: list[str] = Field(min_length=2, max_length=2)
    sequences: list[list[StudyBlock]] = Field(min_length=1)
    assessment_anchor: Literal["block_end", "topic_end", "course_end"]
    primary_delay_days: int = Field(ge=1)
    contrast_within_topic: bool = False
    precision_basis: Literal["power", "interval_width", "not_estimated"]
    assumed_true_difference: float | None = None
    target_power: float | None = Field(default=None, gt=0, lt=1)
    allocation_design: Literal["crossover", "parallel"] = "crossover"
    confirmatory_analysis: ConfirmatoryAnalysis | None = None

    def findings(self, noninferiority: bool) -> list[str]:
        findings = set()
        primary_arms = {_label(arm) for arm in self.primary_arms}
        assigned_primary_arms = set()
        pooled_arms_by_topic: dict[str, set[str]] = {}
        analysis = self.confirmatory_analysis
        if analysis:
            if {_label(arm) for arm in analysis.included_arms} != primary_arms:
                findings.add("primary_confirmatory_arms_mismatch")
            if ((analysis.contrast_scope == "parallel_groups") != (self.allocation_design == "parallel")
                or (self.contrast_within_topic and analysis.contrast_scope != "within_sequence"
                    and self.allocation_design == "crossover")):
                findings.add("schedule_contrast_scope_mismatch")
            if analysis.selection_rule == "outcome_dependent" or (
                analysis.selection_rule == "prespecified_error_control" and not (analysis.error_control or "").strip()
            ):
                findings.add("confirmatory_analysis_outcome_dependent")
            if self.precision_basis != "not_estimated" and (
                analysis.minimum_units_per_arm is None or not (analysis.variance_basis or "").strip()
                or (self.precision_basis == "power" and not (analysis.decision_threshold_basis or "").strip())
            ):
                findings.add("schedule_precision_inputs_missing")
        if len(primary_arms) != 2:
            findings.add("schedule_primary_arms_not_distinct")
        for sequence in self.sequences:
            blocks = sorted(sequence, key=lambda block: block.start_week)
            if (not blocks or blocks[0].start_week != self.intervention_start_week
                or blocks[-1].start_week + blocks[-1].duration_weeks - 1 != self.intervention_end_week
                or any(a.start_week + a.duration_weeks > b.start_week for a, b in zip(blocks, blocks[1:]))):
                findings.add("schedule_weeks_inconsistent")
            sequence_arms = {_label(block.arm) for block in blocks}
            assigned_primary_arms.update(sequence_arms & primary_arms)
            if self.allocation_design == "parallel" and len(sequence_arms) > 1:
                findings.add("schedule_parallel_group_switches_arms")
            if self.allocation_design == "crossover" and not primary_arms <= sequence_arms:
                findings.add("schedule_primary_arms_missing")
            arms_by_topic: dict[str, set[str]] = {}
            for block in blocks:
                topic = block.topic.strip().casefold()
                arms_by_topic.setdefault(topic, set()).add(_label(block.arm))
                pooled_arms_by_topic.setdefault(topic, set()).add(_label(block.arm))
            if self.allocation_design == "crossover" and (
                self.contrast_within_topic or (analysis and analysis.contrast_scope == "within_sequence")
            ):
                if any(arms & primary_arms and not primary_arms <= arms for arms in arms_by_topic.values()):
                    findings.add("schedule_within_topic_contrast_missing")
            if self.assessment_anchor == "course_end" and len(sequence_arms) > 1:
                findings.add("schedule_endpoint_combines_arms")
            for earlier, later in combinations(blocks, 2):
                if _label(earlier.arm) == _label(later.arm) or _label(earlier.topic) != _label(later.topic):
                    continue
                if self.assessment_anchor == "topic_end":
                    findings.add("schedule_endpoint_combines_arms")
                if self.assessment_anchor == "block_end":
                    gap_days = 7 * (later.start_week - earlier.start_week - earlier.duration_weeks)
                    if gap_days < self.primary_delay_days:
                        findings.add("schedule_retention_window_reexposed")
        if primary_arms - assigned_primary_arms:
            findings.add("schedule_primary_arms_missing")
        comparable_topics = [primary_arms <= arms for arms in pooled_arms_by_topic.values() if arms & primary_arms]
        if len(primary_arms) == 2 and not any(comparable_topics):
            findings.add("schedule_arms_confounded_with_topic")
        elif self.contrast_within_topic and self.allocation_design == "parallel" and not all(comparable_topics):
            findings.add("schedule_within_topic_contrast_missing")
        if noninferiority and self.precision_basis == "power":
            if self.assumed_true_difference is None or self.target_power is None:
                findings.add("schedule_noninferiority_power_unspecified")
        return sorted(findings)

    def timing_label(self, language="en") -> str:
        if language == "zh":
            anchor = {"block_end": "每个区块", "topic_end": "每个主题", "course_end": "课程或干预"}[self.assessment_anchor]
            return f"{anchor}结束后第 {self.primary_delay_days} 天"
        anchor = {"block_end": "each block", "topic_end": "each topic", "course_end": "the course"}[self.assessment_anchor]
        return f"{self.primary_delay_days} days after the end of {anchor}"

    def course_delayed_day(self):
        return 7 * self.intervention_end_week + self.primary_delay_days

    def assessment_time_matches(self, text, *, structured=False, course_date_aliases=False):
        """Check a primary timing field against an explicit course week/day, when present."""
        if not course_date_aliases or self.assessment_anchor != "course_end":
            return self.timing_matches(text, structured=structured)

        week_offsets = re.findall(
            r"\b(\d+)[- ]+days?\s+(?:after|following)\s+(?:the\s+)?end\s+of\s+week\s+(\d+)\b",
            text, re.I,
        )
        absolute_days = re.findall(r"\b(?:calendar|absolute)\s+day\s+(\d+)\b", text, re.I)
        if any(int(day) != self.course_delayed_day() for day in absolute_days):
            return False
        if week_offsets:
            return all((int(delay), int(week)) == (self.primary_delay_days, self.intervention_end_week)
                       for delay, week in week_offsets)
        return self.timing_matches(text, structured=structured)

    def conflicts_with_requested_timing(self, text, *, check_each=False):
        anchors = {
            "course": "course_end", "intervention": "course_end", "课程": "course_end", "干预": "course_end",
            "block": "block_end", "区块": "block_end", "单元": "block_end", "topic": "topic_end", "主题": "topic_end",
        }
        english = re.findall(
            r"\b(\d+)\s+days?\s+after\s+(?:the\s+)?end\s+of\s+(?:the\s+|each\s+)?"
            r"(course|intervention|block|topic)\b", text, re.I,
        )
        chinese = re.findall(r"(课程|干预|区块|单元|主题)结束后\s*第?\s*(\d+)\s*天", text)
        timings = {(int(days), anchors[anchor.lower()]) for days, anchor in english}
        timings.update((int(days), anchors[anchor]) for anchor, days in chinese)
        expected = (self.primary_delay_days, self.assessment_anchor)
        if check_each:
            return bool(timings - {expected})
        return len(timings) == 1 and expected not in timings

    def conflicting_course_day_sentences(self, text, *, canonical=False):
        if self.assessment_anchor != "course_end" and not canonical:
            return []
        expected = self.course_delayed_day()
        result = []
        for sentence in re.split(r"(?<=[.!?。！？])\s+|\n+", text):
            if not re.search(r"\b(?:primary|delayed|retention)\b|延迟|保持测验", sentence, re.I):
                continue
            if re.search(r"\b(?:secondary|exploratory)\b|次要|探索性", sentence, re.I):
                continue
            days = re.findall(r"\babsolute day\s+(\d+)\b|绝对第\s*(\d+)\s*天", sentence, re.I)
            if (self.assessment_anchor == "course_end" and
                any(int(english or chinese) != expected for english, chinese in days)):
                result.append(sentence.strip())
            elif canonical and self.conflicts_with_requested_timing(sentence, check_each=True):
                result.append(sentence.strip())
        return result

    def timing_matches(self, text: str, *, structured=False) -> bool:
        anchors = {
            "block_end": r"\bblock\b",
            "topic_end": r"\btopic\b",
            "course_end": r"\b(?:course|intervention)\b",
        }
        delay = self.primary_delay_days
        duration = rf"\b(?:{delay}[- ]days?|day {delay})\b"
        if delay % 7 == 0:
            weeks = delay // 7
            names = {1: "one", 2: "two", 3: "three", 4: "four", 6: "six", 8: "eight"}
            week_number = f"(?:{weeks}|{names[weeks]})" if weeks in names else str(weeks)
            duration = rf"(?:{duration}|\b{week_number}[- ]weeks?\b)"
        if structured:
            compact = re.sub(r"\s+", "", text)
            ends_by_anchor = {
                "block_end": r"(?:每个)?(?:教学)?(?:区块|单元)",
                "topic_end": r"(?:每个)?主题",
                "course_end": r"(?:课程(?:或干预)?|干预)",
            }
            if re.search(rf"{ends_by_anchor[self.assessment_anchor]}结束后第?{delay}天", compact, re.I):
                return True
            if self.assessment_anchor == "course_end" and all(
                blocks and max(block.start_week + block.duration_weeks - 1 for block in blocks)
                == self.intervention_end_week for blocks in self.sequences
            ):
                anchors["course_end"] = r"\b(?:(?:course|intervention)|(?:last|final) (?:instructional |teaching )?block)\b"
            anchor = anchors[self.assessment_anchor]
            end_phrase = (r"(?:(?:the\s+)?(?:end|completion|last day)\s+of\s+(?:the\s+|each\s+)?|each\s+)"
                          r"(?:(?:instructional|teaching)\s+)?")
            return bool(re.search(rf"{duration}\s+(?:after|following)\s+{end_phrase}{anchor}", text, re.I))
        return bool(re.search(rf"{duration}[^.;\n]{{0,85}}{anchors[self.assessment_anchor]}", text, re.I))


def _label(value: str) -> str:
    return " ".join(value.casefold().split())


NAMED_VARIANT = re.compile(r"\b(?:structured|scaffolded)\b.{0,55}\b(?:LLM|AI|automated)\b", re.I)
POOLED_PRIMARY = re.compile(
    r"\bprimary\s+(?:contrast|comparison|estimand|analysis|effect)\b[^.!?;\n]{0,160}"
    r"(?:\baverag\w*\s+(?:over|across)|\bpool\w*)[^.!?;\n]{0,120}"
    r"\b(?:(?:both|two|all)\s+)?(?:prompting cells|prompt variants|prompting conditions|both prompts)\b", re.I
)
OUTCOME_TRIGGER = re.compile(
    r"\b(?:if|when)\b[^;\n]{0,225}"
    r"(?:\b(?:interaction|carry[ -]?over|observed (?:effect|difference))\b|\|estimate\|)"
    r"[^;\n]{0,125}(?:\bexceeds?\b|\bexcludes?\s+zero\b|\bsignifican\w+|[<>])", re.I
)
PRIMARY_SWITCH = re.compile(
    r"\b(?:fallback|abandon\w*|switch\w*|replac\w*|becomes?|instead)\b", re.I
)


def study_schedule_findings(specification, proposal: str | None = None, *, require_confirmatory=False) -> list[str]:
    design = getattr(specification, "primary_design", None)
    schedule = getattr(specification, "study_schedule", None)
    findings = []
    structured = getattr(specification, "uses_structured_timing", False)
    # Legacy drafts use prose for the estimand. Also check new drafts for prose that contradicts their contract.
    for passage in (getattr(specification, "methodology", ""), proposal or ""):
        for paragraph in re.split(r"\n\s*\n", passage):
            text = " ".join(paragraph.split())
            if design and NAMED_VARIANT.search(design.comparison) and POOLED_PRIMARY.search(text):
                findings.append("primary_confirmatory_arms_mismatch")
            analysis = schedule.confirmatory_analysis if schedule else None
            if (not (analysis and analysis.selection_rule == "prespecified_error_control"
                     and (analysis.error_control or "").strip())
                and re.search(r"\b(?:confirmatory|prespecified|primary (?:analysis|estimand|contrast))\b", text, re.I)
                and not re.search(r"\b(?:external|independent)\s+pilot\b", text, re.I)
                and OUTCOME_TRIGGER.search(text) and PRIMARY_SWITCH.search(text)):
                findings.append("confirmatory_analysis_outcome_dependent")
    if schedule is None:
        if getattr(specification, "research_method", None) in {"computational", "literature_review"}:
            return list(dict.fromkeys(findings))
        if design and re.search(r"\bcross[- ]?over\b", design.comparison, re.I):
            findings.append("structured_crossover_schedule_missing")
        elif require_confirmatory and design and re.search(r"\bparallel[ -]groups?\b", design.comparison, re.I):
            findings.append("structured_parallel_schedule_missing")
        return list(dict.fromkeys(findings))
    if require_confirmatory and schedule.confirmatory_analysis is None:
        findings.append("schedule_confirmatory_analysis_missing")
    findings.extend(schedule.findings(bool(design and design.noninferiority)))
    if not design or not schedule.assessment_time_matches(
        design.assessment_time or "", structured=structured,
        course_date_aliases=getattr(specification, "uses_course_date_aliases", False),
    ):
        findings.append("schedule_primary_timing_mismatch")
    if proposal is not None and not schedule.timing_matches(proposal, structured=structured):
        findings.append("schedule_proposal_timing_mismatch")
    if structured:
        canonical = getattr(specification, "uses_canonical_report_timing", False)
        if schedule.conflicting_course_day_sentences(getattr(specification, "methodology", ""), canonical=canonical):
            findings.append("schedule_methodology_day_mismatch")
        if proposal and schedule.conflicting_course_day_sentences(proposal, canonical=canonical):
            findings.append("schedule_proposal_timing_mismatch")
    if (proposal and design and design.noninferiority and schedule.precision_basis != "power"
        and re.search(r"half.width(?:(?![.!?]\s)[^\n]){0,95}\b(?:adequate|comfortably|sufficient)\b", proposal, re.I)):
        findings.append("schedule_width_claimed_as_power")
    return list(dict.fromkeys(findings))
