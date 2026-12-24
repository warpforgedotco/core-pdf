# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import math
from typing import Any

from core_pdf.impl.base.diagnostics import LIMIT, MALFORMED, report
from core_pdf.impl.base.values import lenient_float, lenient_int
from core_pdf.impl.spec.exceptions import PdfParseError, PdfUnsupportedError
from core_pdf.impl.spec.s_07_filters.errors import FilterError
from core_pdf.impl.spec.s_07_syntax.stream import PdfStream
from core_pdf.impl.spec.s_07_syntax_primitives.coercion import parse_float
from core_pdf.impl.spec.s_08_graphics import pdf_function
from core_pdf.impl.spec.s_08_graphics.pdf_function import PdfFunctionEvaluator


def number_array(value: Any, *, python_syntax: bool = True) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    output: list[float] = []
    for item in value:
        parsed = parse_float(item, None, python_syntax=python_syntax)
        if parsed is None:
            return ()
        output.append(parsed)
    return tuple(output)


def output_range(value: object, count: int) -> tuple[float, ...] | None:
    """The Range of an exponential or stitching function of count outputs as the pairs
    that clip them, or None when it has none. A Range with too few pairs, or a number that
    is not finite, does not describe the outputs: it is reported and not used. An upper
    bound below its lower one is the lower one, as for a sampled function."""
    if value is None:
        return None
    values = number_array(value)
    if len(values) < 2 * count or not all(math.isfinite(number) for number in values):
        report(MALFORMED, "function", "a function's Range does not fit its outputs")
        return None
    return tuple(
        bound
        for lower, upper in zip(values[: 2 * count : 2], values[1 : 2 * count : 2], strict=True)
        for bound in (lower, max(lower, upper))
    )


def with_stitching_range(
    evaluate: PdfFunctionEvaluator, value: object, domain: object
) -> PdfFunctionEvaluator:
    """A stitching function's evaluator, clipping to its Range (ISO 32000-2 7.10.1). Its
    parts say how many outputs it has, so it is asked for those of its Domain's start."""
    if value is None:
        return evaluate
    try:
        count = len(evaluate(number_array(domain)[0]))
    except TypeError, ValueError, ArithmeticError, IndexError:
        return evaluate
    ranges = output_range(value, count)
    return evaluate if ranges is None else pdf_function.with_pdf_function_range(evaluate, ranges)


def compile_unordered_stitching(
    functions: list[Any],
    domain: tuple[float, float],
    bounds: tuple[float, ...],
    encode: tuple[float, ...],
    counted: pdf_function.FunctionParts,
) -> PdfFunctionEvaluator:
    parts = tuple(compile_pdf_function(entry, counted) for entry in functions)
    domain_min, domain_max = domain

    def evaluate(*inputs: float) -> tuple[float, ...]:
        if len(inputs) != 1:
            raise ValueError("invalid stitching function input count")
        value = max(domain_min, min(domain_max, inputs[0]))
        index = 0
        while index < len(bounds) and value >= bounds[index]:
            index += 1
        low = bounds[index - 1] if index > 0 else domain_min
        high = bounds[index] if index < len(bounds) else domain_max
        enc0 = encode[index * 2]
        enc1 = encode[index * 2 + 1]
        encoded = enc0 if high == low else enc0 + (value - low) * (enc1 - enc0) / (high - low)
        return parts[index](encoded)

    return evaluate


def compile_pdf_function(
    function: Any, counted: pdf_function.FunctionParts | None = None
) -> PdfFunctionEvaluator:
    """The function's evaluator. counted holds the functions compiled so far for the one
    this is a part of, and stops them at MAX_FUNCTION_PARTS."""
    if counted is None:
        counted = pdf_function.FunctionParts()
    try:
        counted.add()
    except ValueError:
        report(LIMIT, "function", "a function has too many parts and was not used")
        raise
    if callable(function):

        def evaluate_callable(*inputs: float) -> tuple[float, ...]:
            result = function(*inputs)
            return (
                tuple(float(value) for value in result)
                if isinstance(result, (list, tuple))
                else (float(result),)
            )

        return evaluate_callable
    if isinstance(function, (list, tuple)):
        if function and all(
            isinstance(part, (dict, PdfStream)) or callable(part) for part in function
        ):
            return pdf_function.compile_function_array(
                tuple(compile_pdf_function(part, counted) for part in function)
            )
        try:
            constants = tuple(float(value) for value in function)
        except (TypeError, ValueError) as exc:
            raise ValueError("invalid PDF function") from exc
        if not constants:
            raise ValueError("invalid PDF function")
        return lambda *_inputs: constants
    source_dictionary = function.dictionary if isinstance(function, PdfStream) else function
    if not isinstance(source_dictionary, dict):
        raise ValueError("invalid PDF function")
    dictionary = dict(source_dictionary)
    kind = lenient_int(dictionary.get("FunctionType"), -1)
    dictionary["FunctionType"] = kind
    output_bounds = dictionary.pop("Range", None) if kind in {2, 3} else None
    for name in ("Domain", "Range", "Decode"):
        values = number_array(dictionary.get(name))
        if values:
            dictionary[name] = values
    if kind == 0:
        dictionary["Order"] = 1
        dictionary["BitsPerSample"] = lenient_int(dictionary.get("BitsPerSample"), 0)
        sizes = dictionary.get("Size")
        if isinstance(sizes, (list, tuple)):
            sizes = tuple(lenient_int(value, 0) or 0 for value in sizes)
            dictionary["Size"] = sizes
            domain = dictionary.get("Domain")
            if isinstance(domain, (list, tuple)):
                dictionary["Domain"] = number_array(domain[: 2 * len(sizes)], python_syntax=False)
            raw_encode = dictionary.get("Encode")
            encodes: list[float] = []
            for index, size in enumerate(sizes):
                lower, upper = 0.0, float(size - 1)
                if isinstance(raw_encode, (list, tuple)) and len(raw_encode) >= len(sizes) * 2:
                    parsed_lower = lenient_float(raw_encode[index * 2], None)
                    parsed_upper = lenient_float(raw_encode[index * 2 + 1], None)
                    if parsed_lower is not None and parsed_upper is not None:
                        lower, upper = parsed_lower, parsed_upper
                encodes.extend((lower, upper))
            dictionary["Encode"] = encodes
        raw_range = dictionary.get("Range")
        if isinstance(raw_range, (list, tuple)):
            ranges = number_array(raw_range[: len(raw_range) // 2 * 2], python_syntax=False)
            dictionary["Range"] = tuple(
                value
                for lower, upper in zip(ranges[::2], ranges[1::2], strict=True)
                for value in (lower, max(lower, upper))
            )
            if dictionary.get("Decode") is None:
                dictionary["Decode"] = ranges
            else:
                decodes = number_array(dictionary["Decode"])
                if decodes and all(math.isfinite(value) for value in decodes):
                    dictionary["Decode"] = decodes[: len(ranges)]
    if kind in {2, 3} and dictionary.get("Domain") is None:
        dictionary["Domain"] = [0.0, 1.0]
    elif kind in {2, 3}:
        dictionary["Domain"] = number_array(dictionary.get("Domain"))[:2]
    if kind == 2:
        if dictionary.get("N") is None:
            dictionary["N"] = 1.0
        else:
            dictionary["N"] = lenient_float(dictionary["N"], None)
        c0 = list(number_array(dictionary.get("C0")) or (0.0,))
        c1 = list(number_array(dictionary.get("C1")) or (1.0,))
        count = max(len(c0), len(c1))
        c0.extend([c0[-1]] * (count - len(c0)))
        c1.extend([c1[-1]] * (count - len(c1)))
        dictionary.update(C0=c0, C1=c1)
        clip = output_range(output_bounds, count)
        if clip is not None:
            dictionary["Range"] = clip
        exponent = dictionary["N"]
        inputs = dictionary["Domain"]
        if (
            exponent is not None
            and len(inputs) == 2
            and (
                (inputs[0] < 0 and not exponent.is_integer())
                or (exponent < 0 and inputs[0] <= 0 <= inputs[1])
            )
        ):
            report(
                MALFORMED,
                "function",
                "an exponential function's Domain has inputs its exponent gives no value, "
                "and their outputs are zero",
            )
    if kind == 3:
        functions = dictionary.get("Functions")
        if isinstance(functions, (list, tuple)) and functions:
            bounds = number_array(dictionary.get("Bounds"))
            count = len(bounds) + 1
            functions = list(functions[:count])
            functions.extend([functions[-1]] * (count - len(functions)))
            encode = number_array(dictionary.get("Encode"))
            encode = tuple(
                encode[index] if index < len(encode) else float(index % 2)
                for index in range(2 * count)
            )
            dictionary.update(Functions=functions, Bounds=bounds, Encode=encode)
            domain = number_array(dictionary["Domain"])
            if (
                len(domain) == 2
                and domain[0] <= domain[1]
                and all(math.isfinite(value) for value in (*domain, *bounds, *encode))
                and any(
                    lower >= upper or upper > domain[1]
                    for lower, upper in zip((domain[0], *bounds), bounds)
                )
            ):
                return with_stitching_range(
                    compile_unordered_stitching(
                        functions, (domain[0], domain[1]), bounds, encode, counted
                    ),
                    output_bounds,
                    domain,
                )
    prepared = (
        function.replace(dictionary=dictionary, spec=function.spec)
        if isinstance(function, PdfStream)
        else dictionary
    )
    if kind in {0, 4} and isinstance(prepared, PdfStream):
        try:
            decoded = prepared.data
        except (
            TypeError,
            ValueError,
            ArithmeticError,
            FilterError,
            PdfParseError,
            PdfUnsupportedError,
        ) as error:
            label = "sampled" if kind == 0 else "calculator"
            raise ValueError(f"invalid {label} PDF function") from error
        prepared = prepared.replace(raw_data=decoded, spec=None, decoder=None)
    compiled = pdf_function.compile_pdf_function(
        prepared, compile_nested=lambda part: compile_pdf_function(part, counted)
    )
    if kind == 3:
        return with_stitching_range(compiled, output_bounds, dictionary.get("Domain"))
    return compiled
