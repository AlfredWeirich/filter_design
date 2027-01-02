//! Self-contained in-memory serde round-trip and invariant tests (without `serde_json`).

use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;
use num_complex::Complex64;
use serde::de::{self, DeserializeSeed, EnumAccess, MapAccess, SeqAccess, VariantAccess, Visitor};
use serde::ser::{self, SerializeMap, SerializeSeq, SerializeStruct, SerializeStructVariant, SerializeTuple, SerializeTupleStruct, SerializeTupleVariant};
use serde::{Deserialize, Serialize};

use crate::digital::{Biquad, FirFilter, FirSymmetry, FirWindow, SosFilter};
use crate::order::{BandEdgesSpec, FilterMaskSpec};
use crate::tf::{AnalogTf, DigitalTf};
use crate::zpk::{AnalogZpk, DigitalZpk};

/// Minimal in-memory value format for serde tests in `no_std` + `alloc`.
#[derive(Debug, Clone, PartialEq)]
enum Val {
    Bool(bool),
    I64(i64),
    U64(u64),
    F64(f64),
    Str(String),
    None,
    Some(alloc::boxed::Box<Val>),
    Seq(Vec<Val>),
    Map(Vec<(Val, Val)>),
}

#[derive(Debug, Clone)]
struct TestSerError(String);

impl fmt::Display for TestSerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl serde::ser::StdError for TestSerError {}

impl ser::Error for TestSerError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self(msg.to_string())
    }
}

impl de::Error for TestSerError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self(msg.to_string())
    }
}

struct ValSerializer;

impl ser::Serializer for ValSerializer {
    type Ok = Val;
    type Error = TestSerError;
    type SerializeSeq = SeqSer;
    type SerializeTuple = SeqSer;
    type SerializeTupleStruct = SeqSer;
    type SerializeTupleVariant = VariantSeqSer;
    type SerializeMap = MapSer;
    type SerializeStruct = StructSer;
    type SerializeStructVariant = VariantStructSer;

    fn serialize_bool(self, v: bool) -> Result<Val, Self::Error> { Ok(Val::Bool(v)) }
    fn serialize_i8(self, v: i8) -> Result<Val, Self::Error> { Ok(Val::I64(v.into())) }
    fn serialize_i16(self, v: i16) -> Result<Val, Self::Error> { Ok(Val::I64(v.into())) }
    fn serialize_i32(self, v: i32) -> Result<Val, Self::Error> { Ok(Val::I64(v.into())) }
    fn serialize_i64(self, v: i64) -> Result<Val, Self::Error> { Ok(Val::I64(v)) }
    fn serialize_u8(self, v: u8) -> Result<Val, Self::Error> { Ok(Val::U64(v.into())) }
    fn serialize_u16(self, v: u16) -> Result<Val, Self::Error> { Ok(Val::U64(v.into())) }
    fn serialize_u32(self, v: u32) -> Result<Val, Self::Error> { Ok(Val::U64(v.into())) }
    fn serialize_u64(self, v: u64) -> Result<Val, Self::Error> { Ok(Val::U64(v)) }
    fn serialize_f32(self, v: f32) -> Result<Val, Self::Error> { Ok(Val::F64(f64::from(v))) }
    fn serialize_f64(self, v: f64) -> Result<Val, Self::Error> { Ok(Val::F64(v)) }
    fn serialize_char(self, v: char) -> Result<Val, Self::Error> { Ok(Val::Str(v.to_string())) }
    fn serialize_str(self, v: &str) -> Result<Val, Self::Error> { Ok(Val::Str(v.to_string())) }
    fn serialize_bytes(self, v: &[u8]) -> Result<Val, Self::Error> {
        Ok(Val::Seq(v.iter().map(|&b| Val::U64(b.into())).collect()))
    }
    fn serialize_none(self) -> Result<Val, Self::Error> { Ok(Val::None) }
    fn serialize_some<T: ?Sized + Serialize>(self, v: &T) -> Result<Val, Self::Error> {
        Ok(Val::Some(alloc::boxed::Box::new(v.serialize(ValSerializer)?)))
    }
    fn serialize_unit(self) -> Result<Val, Self::Error> { Ok(Val::None) }
    fn serialize_unit_struct(self, _: &'static str) -> Result<Val, Self::Error> { Ok(Val::None) }
    fn serialize_unit_variant(self, _: &'static str, _: u32, variant: &'static str) -> Result<Val, Self::Error> {
        Ok(Val::Str(variant.to_string()))
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(self, _: &'static str, v: &T) -> Result<Val, Self::Error> {
        v.serialize(ValSerializer)
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(self, _: &'static str, _: u32, variant: &'static str, v: &T) -> Result<Val, Self::Error> {
        Ok(Val::Map(alloc::vec![(Val::Str(variant.to_string()), v.serialize(ValSerializer)?)]))
    }
    fn serialize_seq(self, _: Option<usize>) -> Result<SeqSer, Self::Error> { Ok(SeqSer(Vec::new())) }
    fn serialize_tuple(self, _: usize) -> Result<SeqSer, Self::Error> { Ok(SeqSer(Vec::new())) }
    fn serialize_tuple_struct(self, _: &'static str, _: usize) -> Result<SeqSer, Self::Error> { Ok(SeqSer(Vec::new())) }
    fn serialize_tuple_variant(self, _: &'static str, _: u32, variant: &'static str, _: usize) -> Result<VariantSeqSer, Self::Error> {
        Ok(VariantSeqSer { variant: variant.to_string(), items: Vec::new() })
    }
    fn serialize_map(self, _: Option<usize>) -> Result<MapSer, Self::Error> { Ok(MapSer { key: None, entries: Vec::new() }) }
    fn serialize_struct(self, _: &'static str, _: usize) -> Result<StructSer, Self::Error> { Ok(StructSer(Vec::new())) }
    fn serialize_struct_variant(self, _: &'static str, _: u32, variant: &'static str, _: usize) -> Result<VariantStructSer, Self::Error> {
        Ok(VariantStructSer { variant: variant.to_string(), fields: Vec::new() })
    }
}

struct SeqSer(Vec<Val>);
impl SerializeSeq for SeqSer {
    type Ok = Val; type Error = TestSerError;
    fn serialize_element<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), Self::Error> {
        self.0.push(v.serialize(ValSerializer)?); Ok(())
    }
    fn end(self) -> Result<Val, Self::Error> { Ok(Val::Seq(self.0)) }
}
impl SerializeTuple for SeqSer {
    type Ok = Val; type Error = TestSerError;
    fn serialize_element<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), Self::Error> {
        SerializeSeq::serialize_element(self, v)
    }
    fn end(self) -> Result<Val, Self::Error> { SerializeSeq::end(self) }
}
impl SerializeTupleStruct for SeqSer {
    type Ok = Val; type Error = TestSerError;
    fn serialize_field<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), Self::Error> {
        SerializeSeq::serialize_element(self, v)
    }
    fn end(self) -> Result<Val, Self::Error> { SerializeSeq::end(self) }
}

struct VariantSeqSer { variant: String, items: Vec<Val> }
impl SerializeTupleVariant for VariantSeqSer {
    type Ok = Val; type Error = TestSerError;
    fn serialize_field<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), Self::Error> {
        self.items.push(v.serialize(ValSerializer)?); Ok(())
    }
    fn end(self) -> Result<Val, Self::Error> {
        Ok(Val::Map(alloc::vec![(Val::Str(self.variant), Val::Seq(self.items))]))
    }
}

struct MapSer { key: Option<Val>, entries: Vec<(Val, Val)> }
impl SerializeMap for MapSer {
    type Ok = Val; type Error = TestSerError;
    fn serialize_key<T: ?Sized + Serialize>(&mut self, k: &T) -> Result<(), Self::Error> {
        self.key = Some(k.serialize(ValSerializer)?); Ok(())
    }
    fn serialize_value<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), Self::Error> {
        let k = self.key.take().ok_or_else(|| ser::Error::custom("missing key"))?;
        self.entries.push((k, v.serialize(ValSerializer)?)); Ok(())
    }
    fn end(self) -> Result<Val, Self::Error> { Ok(Val::Map(self.entries)) }
}

struct StructSer(Vec<(Val, Val)>);
impl SerializeStruct for StructSer {
    type Ok = Val; type Error = TestSerError;
    fn serialize_field<T: ?Sized + Serialize>(&mut self, k: &'static str, v: &T) -> Result<(), Self::Error> {
        self.0.push((Val::Str(k.to_string()), v.serialize(ValSerializer)?)); Ok(())
    }
    fn end(self) -> Result<Val, Self::Error> { Ok(Val::Map(self.0)) }
}

struct VariantStructSer { variant: String, fields: Vec<(Val, Val)> }
impl SerializeStructVariant for VariantStructSer {
    type Ok = Val; type Error = TestSerError;
    fn serialize_field<T: ?Sized + Serialize>(&mut self, k: &'static str, v: &T) -> Result<(), Self::Error> {
        self.fields.push((Val::Str(k.to_string()), v.serialize(ValSerializer)?)); Ok(())
    }
    fn end(self) -> Result<Val, Self::Error> {
        Ok(Val::Map(alloc::vec![(Val::Str(self.variant), Val::Map(self.fields))]))
    }
}

struct ValDe(Val);

impl<'de> de::Deserializer<'de> for ValDe {
    type Error = TestSerError;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self.0 {
            Val::Bool(b) => visitor.visit_bool(b),
            Val::I64(i) => visitor.visit_i64(i),
            Val::U64(u) => visitor.visit_u64(u),
            Val::F64(f) => visitor.visit_f64(f),
            Val::Str(s) => visitor.visit_string(s),
            Val::None => visitor.visit_none(),
            Val::Some(v) => visitor.visit_some(ValDe(*v)),
            Val::Seq(items) => visitor.visit_seq(SeqDe(items.into_iter())),
            Val::Map(entries) => visitor.visit_map(MapDe { iter: entries.into_iter(), value: None }),
        }
    }

    fn deserialize_option<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self.0 {
            Val::None => visitor.visit_none(),
            Val::Some(v) => visitor.visit_some(ValDe(*v)),
            other => visitor.visit_some(ValDe(other)),
        }
    }

    fn deserialize_enum<V: Visitor<'de>>(
        self,
        _: &'static str,
        _: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        match self.0 {
            Val::Str(s) => visitor.visit_enum(EnumDe { variant: s, value: None }),
            Val::Map(mut entries) if entries.len() == 1 => {
                let (k, v) = entries.remove(0);
                let Val::Str(variant) = k else {
                    return Err(de::Error::custom("enum key must be string"));
                };
                visitor.visit_enum(EnumDe { variant, value: Some(v) })
            }
            _ => Err(de::Error::custom("expected enum representation")),
        }
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
        bytes byte_buf unit unit_struct newtype_struct seq tuple tuple_struct map
        struct identifier ignored_any
    }
}

struct SeqDe(alloc::vec::IntoIter<Val>);
impl<'de> SeqAccess<'de> for SeqDe {
    type Error = TestSerError;
    fn next_element_seed<T: DeserializeSeed<'de>>(&mut self, seed: T) -> Result<Option<T::Value>, Self::Error> {
        match self.0.next() {
            Some(v) => seed.deserialize(ValDe(v)).map(Some),
            None => Ok(None),
        }
    }
}

struct MapDe { iter: alloc::vec::IntoIter<(Val, Val)>, value: Option<Val> }
impl<'de> MapAccess<'de> for MapDe {
    type Error = TestSerError;
    fn next_key_seed<K: DeserializeSeed<'de>>(&mut self, seed: K) -> Result<Option<K::Value>, Self::Error> {
        match self.iter.next() {
            Some((k, v)) => { self.value = Some(v); seed.deserialize(ValDe(k)).map(Some) }
            None => Ok(None),
        }
    }
    fn next_value_seed<V: DeserializeSeed<'de>>(&mut self, seed: V) -> Result<V::Value, Self::Error> {
        let v = self.value.take().ok_or_else(|| de::Error::custom("missing map value"))?;
        seed.deserialize(ValDe(v))
    }
}

struct EnumDe { variant: String, value: Option<Val> }
impl<'de> EnumAccess<'de> for EnumDe {
    type Error = TestSerError;
    type Variant = Self;
    fn variant_seed<V: DeserializeSeed<'de>>(self, seed: V) -> Result<(V::Value, Self), Self::Error> {
        let v = seed.deserialize(ValDe(Val::Str(self.variant.clone())))?;
        Ok((v, self))
    }
}
impl<'de> VariantAccess<'de> for EnumDe {
    type Error = TestSerError;
    fn unit_variant(self) -> Result<(), Self::Error> { Ok(()) }
    fn newtype_variant_seed<T: DeserializeSeed<'de>>(self, seed: T) -> Result<T::Value, Self::Error> {
        seed.deserialize(ValDe(self.value.ok_or_else(|| de::Error::custom("missing payload"))?))
    }
    fn tuple_variant<V: Visitor<'de>>(self, _: usize, visitor: V) -> Result<V::Value, Self::Error> {
        de::Deserializer::deserialize_seq(ValDe(self.value.ok_or_else(|| de::Error::custom("missing payload"))?), visitor)
    }
    fn struct_variant<V: Visitor<'de>>(self, _: &'static [&'static str], visitor: V) -> Result<V::Value, Self::Error> {
        de::Deserializer::deserialize_map(ValDe(self.value.ok_or_else(|| de::Error::custom("missing payload"))?), visitor)
    }
}

fn roundtrip<T>(value: &T) -> T
where
    T: Serialize + for<'de> Deserialize<'de>,
{
    let val = value.serialize(ValSerializer).unwrap();
    T::deserialize(ValDe(val)).unwrap()
}

#[test]
fn serde_roundtrips_preserve_values_and_reject_invalid_invariants() {
    let azpk = AnalogZpk::new(
        alloc::vec![Complex64::new(0.0, 2.0), Complex64::new(0.0, -2.0)],
        alloc::vec![Complex64::new(-1.0, 1.0), Complex64::new(-1.0, -1.0)],
        0.5,
    )
    .unwrap();
    assert_eq!(roundtrip(&azpk), azpk);

    let dzpk = DigitalZpk::new(
        alloc::vec![Complex64::new(-1.0, 0.0)],
        alloc::vec![Complex64::new(0.5, 0.0)],
        0.25,
    )
    .unwrap();
    assert_eq!(roundtrip(&dzpk), dzpk);

    let atf = AnalogTf::from_ascending(&[1.0], &[1.0, 1.4, 1.0]).unwrap();
    assert_eq!(roundtrip(&atf), atf);

    let dtf = DigitalTf::new(alloc::vec![0.25, 0.5, 0.25], alloc::vec![1.0, -0.2, 0.1]).unwrap();
    assert_eq!(roundtrip(&dtf), dtf);

    let bq = Biquad::peaking(1_000.0, 2.0, 4.5, 48_000.0).unwrap();
    assert_eq!(roundtrip(&bq), bq);

    let sos = SosFilter::butter_lowpass(4, 2_000.0, 48_000.0).unwrap();
    assert_eq!(roundtrip(&sos), sos);

    let fir = FirFilter::lowpass(33, 2_500.0, 48_000.0, FirWindow::Tukey { alpha: 0.4 }).unwrap();
    let fir_rt = roundtrip(&fir);
    assert_eq!(fir_rt, fir);
    assert_eq!(fir_rt.symmetry(), FirSymmetry::Symmetric);

    let mask = FilterMaskSpec {
        edges: BandEdgesSpec::Lowpass {
            pass_hz: 1_000.0,
            stop_hz: 2_500.0,
        },
        gpass_db: 0.5,
        gstop_db: 60.0,
        sample_rate_hz: Some(48_000.0),
    };
    assert_eq!(roundtrip(&mask), mask);

    // Invalid invariants must be rejected during deserialization.
    let bad_bq = Val::Map(alloc::vec![
        (Val::Str("b".to_string()), Val::Seq(alloc::vec![Val::F64(1.0), Val::F64(0.0), Val::F64(0.0)])),
        (Val::Str("a".to_string()), Val::Seq(alloc::vec![Val::F64(0.0), Val::F64(0.0), Val::F64(0.0)])),
    ]);
    assert!(Biquad::deserialize(ValDe(bad_bq)).is_err());

    let nan_bq = Val::Map(alloc::vec![
        (Val::Str("b".to_string()), Val::Seq(alloc::vec![Val::F64(f64::NAN), Val::F64(0.0), Val::F64(0.0)])),
        (Val::Str("a".to_string()), Val::Seq(alloc::vec![Val::F64(1.0), Val::F64(0.0), Val::F64(0.0)])),
    ]);
    assert!(Biquad::deserialize(ValDe(nan_bq)).is_err());

    let empty_fir = Val::Map(alloc::vec![(Val::Str("taps".to_string()), Val::Seq(Vec::new()))]);
    assert!(FirFilter::deserialize(ValDe(empty_fir)).is_err());

    let poly = crate::math::poly::Poly::try_new(alloc::vec![1.0, -2.0, 3.0]).unwrap();
    assert_eq!(roundtrip(&poly), poly);

    let nan_poly = Val::Map(alloc::vec![(
        Val::Str("coeffs".to_string()),
        Val::Seq(alloc::vec![Val::F64(1.0), Val::F64(f64::NAN)]),
    )]);
    assert!(crate::math::poly::Poly::deserialize(ValDe(nan_poly)).is_err());

    let inf_poly = Val::Map(alloc::vec![(
        Val::Str("coeffs".to_string()),
        Val::Seq(alloc::vec![Val::F64(f64::INFINITY)]),
    )]);
    assert!(crate::math::poly::Poly::deserialize(ValDe(inf_poly)).is_err());

    let empty_sos = Val::Map(alloc::vec![(
        Val::Str("sections".to_string()),
        Val::Seq(Vec::new()),
    )]);
    assert!(SosFilter::deserialize(ValDe(empty_sos)).is_err());

    let improper_azpk = Val::Map(alloc::vec![
        (
            Val::Str("zeros".to_string()),
            Val::Seq(alloc::vec![Val::Seq(alloc::vec![
                Val::F64(-1.0),
                Val::F64(0.0)
            ])]),
        ),
        (Val::Str("poles".to_string()), Val::Seq(Vec::new())),
        (Val::Str("gain".to_string()), Val::F64(1.0)),
    ]);
    assert!(AnalogZpk::deserialize(ValDe(improper_azpk)).is_err());

    let zero_den_dtf = Val::Map(alloc::vec![
        (Val::Str("b".to_string()), Val::Seq(alloc::vec![Val::F64(1.0)])),
        (Val::Str("a".to_string()), Val::Seq(alloc::vec![Val::F64(0.0)])),
    ]);
    assert!(DigitalTf::deserialize(ValDe(zero_den_dtf)).is_err());
}
