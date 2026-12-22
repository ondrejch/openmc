#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "openmc/cell.h"
#include "openmc/constants.h"
#include "openmc/surface.h"

#include <pugixml.hpp>

#include <cmath>

namespace {

// Helper class to set up and tear down test surfaces
class SurfaceFixture {
public:
  SurfaceFixture()
  {
    pugi::xml_document doc;
    pugi::xml_node surf_node = doc.append_child("surface");
    surf_node.set_name("surface");
    surf_node.append_attribute("id") = "0";
    surf_node.append_attribute("type") = "x-plane";
    surf_node.append_attribute("coeffs") = "1";

    for (int i = 1; i < 10; ++i) {
      surf_node.attribute("id") = i;
      openmc::model::surfaces.push_back(
        std::make_unique<openmc::SurfaceXPlane>(surf_node));
      openmc::model::surface_map[i] = i - 1;
    }
  }

  ~SurfaceFixture()
  {
    openmc::model::surfaces.clear();
    openmc::model::surface_map.clear();
  }
};

// Helper class for testing multiple intersections with the same surface
class MultiIntersectionFixture {
public:
  MultiIntersectionFixture()
  {
    pugi::xml_document doc;

    auto plane = doc.append_child("surface");
    plane.append_attribute("id") = 1;
    plane.append_attribute("type") = "x-plane";
    plane.append_attribute("coeffs") = "5";
    openmc::model::surfaces.push_back(
      std::make_unique<openmc::SurfaceXPlane>(plane));
    openmc::model::surface_map[1] = 0;

    auto sphere = doc.append_child("surface");
    sphere.append_attribute("id") = 2;
    sphere.append_attribute("type") = "sphere";
    sphere.append_attribute("coeffs") = "5 0 0 1";
    openmc::model::surfaces.push_back(
      std::make_unique<openmc::SurfaceSphere>(sphere));
    openmc::model::surface_map[2] = 1;
  }

  ~MultiIntersectionFixture()
  {
    openmc::model::surfaces.clear();
    openmc::model::surface_map.clear();
  }
};

// Helper class for testing coincident surfaces with different representations
class CoincidentSurfaceFixture {
public:
  CoincidentSurfaceFixture()
  {
    pugi::xml_document doc;

    auto cylinder = doc.append_child("surface");
    cylinder.append_attribute("id") = 1;
    cylinder.append_attribute("type") = "z-cylinder";
    cylinder.append_attribute("coeffs") = "0 0 499.0000001";
    openmc::model::surfaces.push_back(
      std::make_unique<openmc::SurfaceZCylinder>(cylinder));
    openmc::model::surface_map[1] = 0;

    auto quadric = doc.append_child("surface");
    quadric.append_attribute("id") = 2;
    quadric.append_attribute("type") = "quadric";
    quadric.append_attribute("coeffs") =
      "1 1 7.498798913309288e-33 -7.498798913309288e-33 "
      "-1.2246467991473532e-16 -1.2246467991473532e-16 0 0 0 "
      "-249001.00009980003";
    openmc::model::surfaces.push_back(
      std::make_unique<openmc::SurfaceQuadric>(quadric));
    openmc::model::surface_map[2] = 1;
  }

  ~CoincidentSurfaceFixture()
  {
    openmc::model::surfaces.clear();
    openmc::model::surface_map.clear();
  }
};

// Helper class for testing a true boundary within roundoff of a virtual
// crossing. A cylinder, a sphere and a torus meet on one circle.
class MeetingSurfacesFixture {
public:
  MeetingSurfacesFixture()
  {
    pugi::xml_document doc;

    auto plane = doc.append_child("surface");
    plane.append_attribute("id") = 1;
    plane.append_attribute("type") = "plane";
    plane.append_attribute("coeffs") = "0 -1.2246467991473532e-16 -1 0";
    openmc::model::surfaces.push_back(
      std::make_unique<openmc::SurfacePlane>(plane));
    openmc::model::surface_map[1] = 0;

    auto outer_cylinder = doc.append_child("surface");
    outer_cylinder.append_attribute("id") = 2;
    outer_cylinder.append_attribute("type") = "quadric";
    outer_cylinder.append_attribute("coeffs") =
      "1 1 1.4997597826618576e-32 0 -2.4492935982947064e-16 0 0 0 0 "
      "-5425.7955999999995";
    openmc::model::surfaces.push_back(
      std::make_unique<openmc::SurfaceQuadric>(outer_cylinder));
    openmc::model::surface_map[2] = 1;

    auto sphere = doc.append_child("surface");
    sphere.append_attribute("id") = 3;
    sphere.append_attribute("type") = "sphere";
    sphere.append_attribute("coeffs") =
      "0 1.4986392655443575e-14 122.37318274850907 147.32";
    openmc::model::surfaces.push_back(
      std::make_unique<openmc::SurfaceSphere>(sphere));
    openmc::model::surface_map[3] = 2;

    auto inner_cylinder = doc.append_child("surface");
    inner_cylinder.append_attribute("id") = 4;
    inner_cylinder.append_attribute("type") = "quadric";
    inner_cylinder.append_attribute("coeffs") =
      "1 1 1.4997597826618576e-32 0 -2.4492935982947064e-16 0 0 0 0 "
      "-4755.246845450428";
    openmc::model::surfaces.push_back(
      std::make_unique<openmc::SurfaceQuadric>(inner_cylinder));
    openmc::model::surface_map[4] = 3;

    auto torus = doc.append_child("surface");
    torus.append_attribute("id") = 5;
    torus.append_attribute("type") = "z-torus";
    torus.append_attribute("coeffs") = "0 0 0 64.82079999999999 8.8392 8.8392";
    openmc::model::surfaces.push_back(
      std::make_unique<openmc::SurfaceZTorus>(torus));
    openmc::model::surface_map[5] = 4;
  }

  ~MeetingSurfacesFixture()
  {
    openmc::model::surfaces.clear();
    openmc::model::surface_map.clear();
  }
};

// Helper class for testing duplicate planes whose coefficients differ by a
// scale factor. Planes 1 and 2 are both the plane x + y = 1.25e-13. Plane 4
// passes through x = 2048, the rounded position where the test ray crosses
// them; the exact crossing is 1.25e-13 cm farther.
class DuplicatePlaneFixture {
public:
  DuplicatePlaneFixture()
  {
    pugi::xml_document doc;

    auto plane = doc.append_child("surface");
    plane.append_attribute("id") = 1;
    plane.append_attribute("type") = "plane";
    plane.append_attribute("coeffs") = "16 16 0 2e-12";
    openmc::model::surfaces.push_back(
      std::make_unique<openmc::SurfacePlane>(plane));
    openmc::model::surface_map[1] = 0;

    auto duplicate = doc.append_child("surface");
    duplicate.append_attribute("id") = 2;
    duplicate.append_attribute("type") = "plane";
    duplicate.append_attribute("coeffs") = "32 32 0 4e-12";
    openmc::model::surfaces.push_back(
      std::make_unique<openmc::SurfacePlane>(duplicate));
    openmc::model::surface_map[2] = 1;

    auto right = doc.append_child("surface");
    right.append_attribute("id") = 3;
    right.append_attribute("type") = "x-plane";
    right.append_attribute("coeffs") = "2049";
    openmc::model::surfaces.push_back(
      std::make_unique<openmc::SurfaceXPlane>(right));
    openmc::model::surface_map[3] = 2;

    auto middle = doc.append_child("surface");
    middle.append_attribute("id") = 4;
    middle.append_attribute("type") = "x-plane";
    middle.append_attribute("coeffs") = "2048";
    openmc::model::surfaces.push_back(
      std::make_unique<openmc::SurfaceXPlane>(middle));
    openmc::model::surface_map[4] = 3;
  }

  ~DuplicatePlaneFixture()
  {
    openmc::model::surfaces.clear();
    openmc::model::surface_map.clear();
  }
};

// Helper class for testing a true entry within roundoff of a virtual crossing.
// Plane 2 lies 5e-13 cm beyond plane 1.
class NearPlanesFixture {
public:
  NearPlanesFixture()
  {
    pugi::xml_document doc;

    auto plane = doc.append_child("surface");
    plane.append_attribute("id") = 1;
    plane.append_attribute("type") = "x-plane";
    plane.append_attribute("coeffs") = "5";
    openmc::model::surfaces.push_back(
      std::make_unique<openmc::SurfaceXPlane>(plane));
    openmc::model::surface_map[1] = 0;

    auto beyond = doc.append_child("surface");
    beyond.append_attribute("id") = 2;
    beyond.append_attribute("type") = "plane";
    beyond.append_attribute("coeffs") = "1e4 0 0 50000.000000005";
    openmc::model::surfaces.push_back(
      std::make_unique<openmc::SurfacePlane>(beyond));
    openmc::model::surface_map[2] = 1;

    auto left = doc.append_child("surface");
    left.append_attribute("id") = 3;
    left.append_attribute("type") = "x-plane";
    left.append_attribute("coeffs") = "-100";
    openmc::model::surfaces.push_back(
      std::make_unique<openmc::SurfaceXPlane>(left));
    openmc::model::surface_map[3] = 2;
  }

  ~NearPlanesFixture()
  {
    openmc::model::surfaces.clear();
    openmc::model::surface_map.clear();
  }
};

// Helper class for testing a surface crossed twice within roundoff: a sphere
// smaller than FP_COINCIDENT that the test ray reaches before two planes.
class SmallSphereFixture {
public:
  SmallSphereFixture()
  {
    pugi::xml_document doc;

    auto sphere = doc.append_child("surface");
    sphere.append_attribute("id") = 1;
    sphere.append_attribute("type") = "sphere";
    sphere.append_attribute("coeffs") = "0 0 0 2.2737367544323206e-13";
    openmc::model::surfaces.push_back(
      std::make_unique<openmc::SurfaceSphere>(sphere));
    openmc::model::surface_map[1] = 0;

    auto plane = doc.append_child("surface");
    plane.append_attribute("id") = 2;
    plane.append_attribute("type") = "x-plane";
    plane.append_attribute("coeffs") = "1";
    openmc::model::surfaces.push_back(
      std::make_unique<openmc::SurfaceXPlane>(plane));
    openmc::model::surface_map[2] = 1;

    auto outer = doc.append_child("surface");
    outer.append_attribute("id") = 3;
    outer.append_attribute("type") = "x-plane";
    outer.append_attribute("coeffs") = "2";
    openmc::model::surfaces.push_back(
      std::make_unique<openmc::SurfaceXPlane>(outer));
    openmc::model::surface_map[3] = 2;
  }

  ~SmallSphereFixture()
  {
    openmc::model::surfaces.clear();
    openmc::model::surface_map.clear();
  }
};

// Helper class for testing planes that the test ray crosses in close
// succession. Along y = 3e-12, z = 1.5e-12, the ray crosses plane 1 at x = 0
// and planes 2, 3, and 4 at x = 0.75e-12, 1.125e-12, and 1.5e-12 cm.
class SuccessivePlanesFixture {
public:
  SuccessivePlanesFixture()
  {
    int id = 0;
    for (const char* coeffs :
      {"1 0 0 0", "4 -1 0 0", "4 -1 -1 0", "1 0 -1 0", "1 0 0 1"}) {
      pugi::xml_document doc;
      auto plane = doc.append_child("surface");
      plane.append_attribute("id") = ++id;
      plane.append_attribute("type") = "plane";
      plane.append_attribute("coeffs") = coeffs;
      openmc::model::surfaces.push_back(
        std::make_unique<openmc::SurfacePlane>(plane));
      openmc::model::surface_map[id] = id - 1;
    }
  }

  ~SuccessivePlanesFixture()
  {
    openmc::model::surfaces.clear();
    openmc::model::surface_map.clear();
  }
};

// Helper class for testing a tangent within roundoff of a virtual crossing. The
// x axis crosses plane 1 at x = -2^-41 and is tangent to the parabolic cylinder
// y = 2^44 x^2 at the origin.
class TangentQuadricFixture {
public:
  TangentQuadricFixture()
  {
    pugi::xml_document doc;

    auto plane = doc.append_child("surface");
    plane.append_attribute("id") = 1;
    plane.append_attribute("type") = "x-plane";
    plane.append_attribute("coeffs") = "-4.5474735088646412e-13";
    openmc::model::surfaces.push_back(
      std::make_unique<openmc::SurfaceXPlane>(plane));
    openmc::model::surface_map[1] = 0;

    auto quadric = doc.append_child("surface");
    quadric.append_attribute("id") = 2;
    quadric.append_attribute("type") = "quadric";
    quadric.append_attribute("coeffs") = "17592186044416 0 0 0 0 0 0 -1 0 0";
    openmc::model::surfaces.push_back(
      std::make_unique<openmc::SurfaceQuadric>(quadric));
    openmc::model::surface_map[2] = 1;

    auto right = doc.append_child("surface");
    right.append_attribute("id") = 3;
    right.append_attribute("type") = "x-plane";
    right.append_attribute("coeffs") = "1";
    openmc::model::surfaces.push_back(
      std::make_unique<openmc::SurfaceXPlane>(right));
    openmc::model::surface_map[3] = 2;
  }

  ~TangentQuadricFixture()
  {
    openmc::model::surfaces.clear();
    openmc::model::surface_map.clear();
  }
};

// Helper class for testing a cone apex within roundoff of a virtual crossing.
// Plane 2 lies 2^-41 cm above the apex of the cone.
class ConeApexFixture {
public:
  ConeApexFixture()
  {
    pugi::xml_document doc;

    auto cone = doc.append_child("surface");
    cone.append_attribute("id") = 1;
    cone.append_attribute("type") = "z-cone";
    cone.append_attribute("coeffs") = "0 0 0 1";
    openmc::model::surfaces.push_back(
      std::make_unique<openmc::SurfaceZCone>(cone));
    openmc::model::surface_map[1] = 0;

    auto plane = doc.append_child("surface");
    plane.append_attribute("id") = 2;
    plane.append_attribute("type") = "z-plane";
    plane.append_attribute("coeffs") = "4.5474735088646412e-13";
    openmc::model::surfaces.push_back(
      std::make_unique<openmc::SurfaceZPlane>(plane));
    openmc::model::surface_map[2] = 1;

    auto bottom = doc.append_child("surface");
    bottom.append_attribute("id") = 3;
    bottom.append_attribute("type") = "z-plane";
    bottom.append_attribute("coeffs") = "-1";
    openmc::model::surfaces.push_back(
      std::make_unique<openmc::SurfaceZPlane>(bottom));
    openmc::model::surface_map[3] = 2;
  }

  ~ConeApexFixture()
  {
    openmc::model::surfaces.clear();
    openmc::model::surface_map.clear();
  }
};

// Helper class for testing an exit just past a virtual crossing whose position
// is rounded. The test ray crosses plane 1 at x = 2048 + 1.25e-13, plane 2 at
// x = 2048 + 1.71875e-13, and plane 3 at x = 2048 + 2^-41 cm. The first two
// positions round to x = 2048, where planes 1 and 2 are not yet crossed.
class RoundedCrossingFixture {
public:
  RoundedCrossingFixture()
  {
    int id = 0;
    for (const char* coeffs : {"16 16 0 2e-12", "32 32 0 5.5e-12",
           "1 0 0 2048.00000000000045474735088646412"}) {
      pugi::xml_document doc;
      auto plane = doc.append_child("surface");
      plane.append_attribute("id") = ++id;
      plane.append_attribute("type") = "plane";
      plane.append_attribute("coeffs") = coeffs;
      openmc::model::surfaces.push_back(
        std::make_unique<openmc::SurfacePlane>(plane));
      openmc::model::surface_map[id] = id - 1;
    }
  }

  ~RoundedCrossingFixture()
  {
    openmc::model::surfaces.clear();
    openmc::model::surface_map.clear();
  }
};

} // anonymous namespace

TEST_CASE("Test region simplification")
{
  SurfaceFixture fixture;

  SECTION("Original bug case from issue #3685")
  {
    // Input: "-1 2 (-3 4) | (-5 6)" was being incorrectly interpreted
    auto region = openmc::Region("(-1 2 (-3 4) | (-5 6))", 0);
    REQUIRE(region.str() == " ( ( -1 2 ( -3 4 ) ) | ( -5 6 ) )");
  }

  SECTION("Simple union - no extra parentheses needed")
  {
    auto region = openmc::Region("1 | 2", 0);
    REQUIRE(region.str() == " 1 | 2");
  }

  SECTION("Intersection then union")
  {
    // Intersection should have higher precedence, so (1 2) grouped
    auto region = openmc::Region("1 2 | 3", 0);
    REQUIRE(region.str() == " ( 1 2 ) | 3");
  }

  SECTION("Union then intersection")
  {
    // The (2 3) intersection should be grouped
    auto region = openmc::Region("1 | 2 3", 0);
    REQUIRE(region.str() == " 1 | ( 2 3 )");
  }

  SECTION("Nested parentheses preserved")
  {
    // These parentheses are meaningful and should be preserved
    auto region = openmc::Region("(1 | 2) (3 | 4)", 0);
    REQUIRE(region.str() == " ( 1 | 2 ) ( 3 | 4 )");
  }

  SECTION("Deep nesting")
  {
    auto region = openmc::Region("((1 2) | (3 4)) 5", 0);
    REQUIRE(region.str() == " ( ( 1 2 ) | ( 3 4 ) ) 5");
  }

  SECTION("Multiple unions")
  {
    auto region = openmc::Region("1 | 2 | 3", 0);
    REQUIRE(region.str() == " 1 | 2 | 3");
  }

  SECTION("Multiple intersections")
  {
    auto region = openmc::Region("1 2 3", 0);
    // Simple cell - no operators in output
    REQUIRE(region.str() == " 1 2 3");
  }

  SECTION("Complex mixed expression")
  {
    auto region = openmc::Region("1 2 | 3 4 | 5 6", 0);
    REQUIRE(region.str() == " ( 1 2 ) | ( 3 4 ) | ( 5 6 )");
  }
}

TEST_CASE("Find boundary after virtual surface crossings")
{
  MultiIntersectionFixture fixture;
  openmc::Region region("-1 | -2", 0);

  SECTION("Starting inside the region")
  {
    // Along +x from x=1, entering the sphere at x=4 is virtual because x < 5.
    // Crossing the plane at x=5 is also virtual because the point is inside
    // the sphere. Exiting the sphere at x=6 is the first true boundary.
    auto [distance, surface] =
      region.distance({1.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, 0);

    REQUIRE(distance == Catch::Approx(5.0));
    REQUIRE(surface == 2);
  }

  SECTION("Starting outside the region")
  {
    // Along -x from x=7, entering the sphere at x=6 is the first boundary.
    auto [distance, surface] =
      region.distance({7.0, 0.0, 0.0}, {-1.0, 0.0, 0.0}, 0);

    REQUIRE(distance == Catch::Approx(1.0));
    REQUIRE(surface == -2);
  }

  SECTION("Starting on a curved surface")
  {
    // Start on the sphere and travel obliquely through it. The plane crossing
    // is virtual, and accumulated roundoff must not cause the sphere exit to
    // be classified as another virtual crossing.
    auto [distance, surface] =
      region.distance({4.2, 0.6, 0.0}, {1.0, 0.0, 0.0}, -2);

    REQUIRE(distance == Catch::Approx(1.6));
    REQUIRE(surface == 2);
  }
}

TEST_CASE("Ignore roundoff-scale virtual surface crossings")
{
  CoincidentSurfaceFixture fixture;

  // These two surfaces describe effectively coincident cylinders, but the
  // small rotation in the general quadric causes their calculated
  // intersections to differ by roundoff. The nearby quadric intersection is
  // virtual and the next meaningful crossing is on the far side of the
  // cylinders.
  openmc::Region region("1 | -2", 0);
  auto [distance, surface] = region.distance(
    {-427.64056354508085, -257.1469395319449, -20.851278766740666},
    {0.8131471271523302, -0.39377148555937275, 0.4286441026822566}, -1);

  REQUIRE(distance == Catch::Approx(603.9161175466262));
  REQUIRE(surface == 1);
}

TEST_CASE("Find a true boundary within roundoff of a virtual crossing")
{
  MeetingSurfacesFixture fixture;

  // The ray passes close to the circle where the inner cylinder, the sphere
  // and the torus meet. Crossing the inner cylinder and then the torus is
  // virtual, but the sphere exit about 2.6e-13 cm after the torus crossing is
  // a true boundary even though it lies within FP_COINCIDENT of the ray
  // position.
  openmc::Region region("1 -2 ((-3 -4) | (-5 4))", 0);
  openmc::Position r {
    -58.611737850111304, 37.75461952261138, -6.016653145582692};
  openmc::Direction u {
    0.6005417828370764, 0.36010250709830244, -0.7139157873645763};
  auto [distance, surface] = region.distance(r, u, 0);

  REQUIRE(distance == Catch::Approx(2.5134641491391148));
  REQUIRE(surface == 3);
  REQUIRE_FALSE(region.contains(r + distance * u, u, surface));
}

TEST_CASE("Ignore virtual crossings of duplicate surfaces")
{
  DuplicatePlaneFixture fixture;
  openmc::Position r {0.0, -2048.0, 0.0};
  openmc::Direction u {1.0, 0.0, 0.0};

  // Planes 1 and 2 are crossed at x = 2048 within roundoff. After crossing
  // plane 1, the ray is still below plane 2 by roundoff, and plane 1 evaluates
  // below itself as well. Since the planes coincide, 1 | -2 holds everywhere,
  // so every crossing at x = 2048 is virtual and plane 3 is the boundary.

  SECTION("Two duplicate planes")
  {
    openmc::Region region("-3 (1 | -2)", 0);
    auto [distance, surface] = region.distance(r, u, 0);

    REQUIRE(distance == Catch::Approx(2049.0));
    REQUIRE(surface == 3);
    REQUIRE_FALSE(region.contains(r + distance * u, u, surface));
  }

  SECTION("A third plane through the rounded crossing")
  {
    for (const char* spec : {"-3 (-4 | 1 | -2)", "-3 (-4 | -2 | 1)"}) {
      INFO(spec);
      openmc::Region region(spec, 0);
      auto [distance, surface] = region.distance(r, u, 0);

      REQUIRE(distance == Catch::Approx(2049.0));
      REQUIRE(surface == 3);
      REQUIRE_FALSE(region.contains(r + distance * u, u, surface));
    }
  }
}

TEST_CASE("Find an entry through duplicate surfaces")
{
  DuplicatePlaneFixture fixture;

  // Starting outside the region, the ray crosses planes 1 and 2 at x = -2048
  // within roundoff, and the region is entered once both are crossed. After
  // each crossing, both planes still evaluate to the side the ray came from.
  openmc::Region region("(-1 -2) | 3", 0);
  openmc::Position r {0.0, 2048.0, 0.0};
  openmc::Direction u {-1.0, 0.0, 0.0};
  auto [distance, surface] = region.distance(r, u, 0);

  REQUIRE(distance == Catch::Approx(2048.0));
  REQUIRE((surface == -1 || surface == -2));

  // contains() takes the side of only one surface as known. At the returned
  // position, the other plane can still evaluate to the side the ray came from,
  // so membership is checked one representable distance farther.
  distance = std::nextafter(distance, openmc::INFTY);
  REQUIRE(region.contains(r + distance * u, u, surface));
}

TEST_CASE("Ignore a second crossing of a surface within roundoff")
{
  SmallSphereFixture fixture;

  // Starting outside the region, the ray enters and leaves the sphere within
  // FP_COINCIDENT. Both crossings are virtual, and the region is entered at
  // plane 2.
  openmc::Region region("(-1 | 2) (1 | 3)", 0);
  openmc::Position r {-std::ldexp(1.0, -19), 0.0, 0.0};
  openmc::Direction u {1.0, 0.0, 0.0};
  auto [distance, surface] = region.distance(r, u, 0);

  REQUIRE(distance == Catch::Approx(1.0 + std::ldexp(1.0, -19)));
  REQUIRE(surface == 2);
  REQUIRE(region.contains(r + distance * u, u, surface));
}

TEST_CASE("Find a true entry within roundoff of a virtual crossing")
{
  NearPlanesFixture fixture;

  // Starting outside the region, crossing plane 1 at x = 5 is virtual.
  // Crossing plane 2 5e-13 cm later enters the region. In the second region,
  // plane 2 appears twice.
  openmc::Position r {0.0, 0.0, 0.0};
  openmc::Direction u {1.0, 0.0, 0.0};
  for (const char* spec : {"(1 2) | -3", "(1 2) | (2 -3)"}) {
    INFO(spec);
    openmc::Region region(spec, 0);
    auto [distance, surface] = region.distance(r, u, 0);

    REQUIRE(distance > 5.0);
    REQUIRE(distance < 5.0 + openmc::FP_COINCIDENT);
    REQUIRE(surface == 2);
    REQUIRE(region.contains(r + distance * u, u, surface));
  }
}

TEST_CASE("Ignore a near crossing that does not change the membership")
{
  SuccessivePlanesFixture fixture;

  // The union holds along the whole ray: -4 until x = 1.5e-12, and (2 3) from
  // x = 1.125e-12. After crossing plane 1, plane 2 is the only surface within
  // FP_COINCIDENT. At that crossing, plane 4 already evaluates to its far side,
  // being within FP_COINCIDENT, and plane 3 does not, so the union evaluates to
  // false on both sides of plane 2. The boundary is plane 5.
  openmc::Region region("-5 (-1 | (2 3) | -4)", 0);
  openmc::Position r {-1.0, 3e-12, 1.5e-12};
  openmc::Direction u {1.0, 0.0, 0.0};
  auto [distance, surface] = region.distance(r, u, 0);

  REQUIRE(distance == Catch::Approx(2.0));
  REQUIRE(surface == 5);
  REQUIRE_FALSE(region.contains(r + distance * u, u, surface));
}

TEST_CASE("Ignore a tangent within roundoff of a virtual crossing")
{
  TangentQuadricFixture fixture;

  // The ray touches the quadric without crossing it, so 2 holds on both sides
  // of the tangent point and the boundary is plane 3.
  openmc::Region region("-3 (-1 | 2)", 0);
  openmc::Position r {-1.0, 0.0, 0.0};
  openmc::Direction u {1.0, 0.0, 0.0};
  auto [distance, surface] = region.distance(r, u, 0);

  REQUIRE(distance == Catch::Approx(2.0));
  REQUIRE(surface == 3);
  REQUIRE_FALSE(region.contains(r + distance * u, u, surface));
}

TEST_CASE("Find an exit within roundoff of a cone apex")
{
  ConeApexFixture fixture;

  // The ray moves down the cone axis, always inside the cone, so the region
  // ends at plane 2, 2^-41 cm before the apex. This close to the apex, the cone
  // evaluates to the side the ray heads for, which is the outside until the
  // apex is reached. The crossing of plane 2 is therefore taken as virtual, and
  // the exit is reported at the apex, where the cone normal is zero.
  openmc::Region region("3 (2 | 1)", 0);
  openmc::Position r {0.0, 0.0, 1.0};
  openmc::Direction u {0.0, 0.0, -1.0};
  auto [distance, surface] = region.distance(r, u, 0);

  REQUIRE(distance == Catch::Approx(1.0));
  REQUIRE(surface == -1);
  REQUIRE_FALSE(region.contains(r + distance * u, u, surface));
}

TEST_CASE("Find a true exit just past a rounded virtual crossing")
{
  RoundedCrossingFixture fixture;

  // The union holds before plane 3 or after plane 1, so crossing plane 1 is
  // virtual and plane 2 is the boundary. At x = 2048, plane 1 evaluates to the
  // side the ray came from, and plane 3 already evaluates to its far side. The
  // region is therefore found on the near side of plane 2 only when plane 1 is
  // kept on the side it was crossed to.
  openmc::Region region("(1 | -3) -2", 0);
  openmc::Position r {0.0, -2048.0, 0.0};
  openmc::Direction u {1.0, 0.0, 0.0};
  auto [distance, surface] = region.distance(r, u, 0);

  REQUIRE(distance == Catch::Approx(2048.0));
  REQUIRE(surface == 2);
  REQUIRE_FALSE(region.contains(r + distance * u, u, surface));
}

TEST_CASE("Ignore a virtual crossing within roundoff of the start")
{
  NearPlanesFixture fixture;

  // The first crossing, plane 2, is 5e-13 cm from the start. Both sides of it
  // are in the region, so the boundary is plane 3.
  openmc::Region region("3 (2 | -2)", 0);
  openmc::Position r {5.000000000001, 0.0, 0.0};
  openmc::Direction u {-1.0, 0.0, 0.0};
  auto [distance, surface] = region.distance(r, u, 0);

  REQUIRE(distance == Catch::Approx(105.0));
  REQUIRE(surface == -3);
  REQUIRE_FALSE(region.contains(r + distance * u, u, surface));
}
