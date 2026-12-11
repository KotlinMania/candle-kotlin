package io.github.kotlinmania.build;

import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import org.gradle.api.Action;
import org.gradle.api.GradleException;
import org.gradle.api.Named;
import org.gradle.api.NamedDomainObjectCollection;
import org.gradle.api.NamedDomainObjectContainer;
import org.gradle.api.Plugin;
import org.gradle.api.Project;
import org.gradle.api.Task;
import org.gradle.api.artifacts.Configuration;
import org.gradle.api.artifacts.ExternalModuleDependencyBundle;
import org.gradle.api.artifacts.VersionCatalog;
import org.gradle.api.artifacts.VersionCatalogsExtension;
import org.gradle.api.attributes.Attribute;
import org.gradle.api.attributes.AttributeContainer;
import org.gradle.api.file.ConfigurableFileCollection;
import org.gradle.api.file.FileCollection;
import org.gradle.api.file.SourceDirectorySet;
import org.gradle.api.provider.Provider;
import org.gradle.api.tasks.TaskCollection;
import org.gradle.api.tasks.TaskProvider;
import org.gradle.api.tasks.bundling.Jar;
import org.gradle.api.tasks.testing.Test;

/**
 * Configures target-architecture source sets ({@code aarch64Main}, {@code x86_64Main}, {@code wasm32Main})
 * and declarative feature partitions ({@code project.feature.<name>.*}) across KMP targets,
 * creating both capability-tagged KLIB/JAR compilations and runnable host feature test tasks.
 */
public class FeaturePartitionPlugin implements Plugin<Project> {
    private static final Set<String> APPLE_TARGETS = Set.of(
        "macosArm64",
        "iosArm64",
        "iosSimulatorArm64",
        "tvosArm64",
        "tvosSimulatorArm64",
        "watchosDeviceArm64",
        "watchosSimulatorArm64"
    );

    private static final Set<String> NON_APPLE_NATIVE_TARGETS = Set.of(
        "linuxX64",
        "linuxArm64",
        "mingwX64",
        "androidNativeArm64",
        "androidNativeX64"
    );

    private static final List<String> AARCH64_SOURCE_SETS = List.of(
        "macosArm64Main",
        "iosArm64Main",
        "iosSimulatorArm64Main",
        "tvosArm64Main",
        "tvosSimulatorArm64Main",
        "watchosDeviceArm64Main",
        "watchosSimulatorArm64Main",
        "linuxArm64Main",
        "androidNativeArm64Main"
    );

    private static final List<String> X86_64_SOURCE_SETS = List.of(
        "linuxX64Main",
        "mingwX64Main",
        "androidNativeX64Main"
    );

    private static final List<String> WASM32_SOURCE_SETS = List.of(
        "wasmJsMain",
        "wasmWasiMain"
    );

    private static final List<String> FFI_ACTUAL_EXCLUDE_SOURCE_SETS = List.of(
        "nativeMain",
        "jvmMain",
        "androidMain",
        "jsMain",
        "wasmJsMain",
        "wasmWasiMain"
    );

    private record FeatureSpec(
        String name,
        String camelName,
        String capName,
        String baseDirRel,
        String mainRelPath,
        String testRelPath,
        Set<String> eligibleTargets,
        String bundleName,
        List<String> dependsOnFeatures,
        List<String> ffiActualPatterns
    ) {}

    @Override
    public void apply(Project project) {
        List<FeatureSpec> specs = readFeatureSpecs(project);
        registerIdePaths(specs);
        project.afterEvaluate(evaluated -> configureProject(evaluated, specs));
    }

    private static void registerIdePaths(List<FeatureSpec> specs) {
        for (FeatureSpec spec : specs) {
            IdeSourceSetSupport.registerSourceSetDir(spec.camelName() + "Main", spec.mainRelPath());
            IdeSourceSetSupport.registerSourceSetDir(spec.camelName() + "Test", spec.testRelPath());
            for (String targetName : spec.eligibleTargets()) {
                IdeSourceSetSupport.registerSourceSetDir(
                    targetName + "Feature" + spec.capName(),
                    spec.baseDirRel() + "/targets/" + targetName + "Main"
                );
                IdeSourceSetSupport.registerSourceSetDir(
                    targetName + "Feature" + spec.capName() + "Test",
                    spec.baseDirRel() + "/targets/" + targetName + "Test"
                );
            }
            if (!spec.ffiActualPatterns().isEmpty()) {
                if (hasAnyNativeTarget(spec.eligibleTargets())) {
                    IdeSourceSetSupport.registerSourceSetDir(
                        "feature" + spec.capName() + "NativeMain",
                        spec.baseDirRel() + "/ffi/nativeMain"
                    );
                }
                if (spec.eligibleTargets().contains("jvm")) {
                    IdeSourceSetSupport.registerSourceSetDir(
                        "feature" + spec.capName() + "JvmMain",
                        spec.baseDirRel() + "/ffi/jvmMain"
                    );
                }
                if (spec.eligibleTargets().contains("js")) {
                    IdeSourceSetSupport.registerSourceSetDir(
                        "feature" + spec.capName() + "JsMain",
                        spec.baseDirRel() + "/ffi/jsMain"
                    );
                }
            }
        }
    }

    private void configureProject(Project project, List<FeatureSpec> specs) {
        Object kotlinExt = project.getExtensions().findByName("kotlin");
        if (kotlinExt == null) {
            return;
        }
        @SuppressWarnings("unchecked")
        NamedDomainObjectContainer<Object> sourceSets =
            (NamedDomainObjectContainer<Object>) invokeNoArg(kotlinExt, "getSourceSets");
        @SuppressWarnings("unchecked")
        NamedDomainObjectCollection<Named> targets =
            (NamedDomainObjectCollection<Named>) invokeNoArg(kotlinExt, "getTargets");

        wireArchitectureSourceSets(project, sourceSets);

        List<Object> mainCompileTasks = new ArrayList<>();
        List<Object> featureTestTasks = new ArrayList<>();

        if (!specs.isEmpty()) {
            excludeFfiActualsFromMainSourceSets(sourceSets, specs);
            VersionCatalog libs = resolveVersionCatalog(project);
            List<Provider<ExternalModuleDependencyBundle>> commonImplBundles = resolveCommonBundles(
                project,
                libs,
                List.of("project.dependencies.commonMainBundle", "project.dependencies.commonMainApiBundle")
            );
            List<Provider<ExternalModuleDependencyBundle>> commonTestBundles = resolveCommonBundles(
                project,
                libs,
                List.of("project.dependencies.commonTestBundle")
            );
            Map<String, Map<String, Object>> compilationsByTargetAndFeature = new LinkedHashMap<>();

            for (FeatureSpec spec : specs) {
                if (!project.file(spec.mainRelPath() + "/kotlin").isDirectory()) {
                    continue;
                }
                Object featureMain = createFeatureMainSourceSet(sourceSets, spec, libs, commonImplBundles);

                Object featureNativeMain = null;
                Object featureJvmMain = null;
                Object featureJsMain = null;
                if (!spec.ffiActualPatterns().isEmpty()) {
                    if (anyNativeTarget(targets, spec.eligibleTargets())) {
                        featureNativeMain = createFfiActualSourceSet(
                            sourceSets,
                            "feature" + spec.capName() + "NativeMain",
                            featureMain,
                            spec.baseDirRel() + "/ffi/nativeMain"
                        );
                    }
                    if (spec.eligibleTargets().contains("jvm") && targets.findByName("jvm") != null) {
                        featureJvmMain = createFfiActualSourceSet(
                            sourceSets,
                            "feature" + spec.capName() + "JvmMain",
                            featureMain,
                            spec.baseDirRel() + "/ffi/jvmMain"
                        );
                    }
                    if (spec.eligibleTargets().contains("js") && targets.findByName("js") != null) {
                        featureJsMain = createFfiActualSourceSet(
                            sourceSets,
                            "feature" + spec.capName() + "JsMain",
                            featureMain,
                            spec.baseDirRel() + "/ffi/jsMain"
                        );
                    }
                }

                Object featureTest = null;
                if (project.file(spec.testRelPath() + "/kotlin").isDirectory()) {
                    List<Provider<ExternalModuleDependencyBundle>> testBundles = new ArrayList<>(commonImplBundles);
                    testBundles.addAll(commonTestBundles);
                    featureTest = createFeatureTestSourceSet(sourceSets, spec, libs, testBundles);
                }

                for (Named target : targets) {
                    String targetName = target.getName();
                    if (!spec.eligibleTargets().contains(targetName)) {
                        continue;
                    }
                    Map<String, Object> targetComps =
                        compilationsByTargetAndFeature.computeIfAbsent(targetName, ignored -> new LinkedHashMap<>());
                    Object mainComp = compilationContainer(target).getByName("main");
                    Object featureComp = createFeatureCompilation(target, spec, mainComp, targetComps);
                    targetComps.put(spec.name(), featureComp);

                    Object compDefaultSs = invokeNoArg(featureComp, "getDefaultSourceSet");
                    attachFeatureSourceParents(
                        target,
                        compDefaultSs,
                        featureMain,
                        featureNativeMain,
                        featureJvmMain,
                        featureJsMain
                    );

                    if (isNativeTarget(target)) {
                        attachFeatureCinterops(project, mainComp, compDefaultSs);
                    }
                    if ("js".equals(targetName)) {
                        wireJsYarnLockDependency(project, invokeNoArg(featureComp, "getCompileTaskProvider"));
                        wireJsResourceYarnLockTasks(project, spec);
                    }

                    exposeCapabilityVariant(project, target, spec, featureComp);
                    mainCompileTasks.add(invokeNoArg(featureComp, "getCompileTaskProvider"));

                    if (featureTest != null) {
                        Object testComp = createFeatureTestCompilation(target, spec, mainComp, featureComp, targetComps);
                        Object testDefaultSs = invokeNoArg(testComp, "getDefaultSourceSet");
                        invokeOneArg(testDefaultSs, "dependsOn", featureTest);
                        if (isNativeTarget(target)) {
                            attachFeatureCinterops(project, mainComp, testDefaultSs);
                        }
                        if ("js".equals(targetName)) {
                            wireJsYarnLockDependency(project, invokeNoArg(testComp, "getCompileTaskProvider"));
                        }
                        Object hostTestTask = registerFeatureTestTask(project, target, spec, testComp);
                        if (hostTestTask != null) {
                            featureTestTasks.add(hostTestTask);
                        }
                    }
                }
            }
        }

        project.getTasks().register("compileFeaturePartitions", task -> {
            task.setGroup("build");
            task.setDescription("Compiles all target-scoped feature KLIB/JAR partitions.");
            task.dependsOn(mainCompileTasks);
        });

        project.getTasks().register("testFeaturePartitions", task -> {
            task.setGroup("verification");
            task.setDescription("Runs host-executable feature partition test suites.");
            task.dependsOn(featureTestTasks);
        });
    }

    private static void wireArchitectureSourceSets(
        Project project,
        NamedDomainObjectContainer<Object> sourceSets
    ) {
        Object commonMain = sourceSets.findByName("commonMain");
        Object nativeMain = sourceSets.findByName("nativeMain");
        wireArchGroup(project, sourceSets, "aarch64Main", "src/targets/aarch64/aarch64Main", nativeMain, AARCH64_SOURCE_SETS);
        wireArchGroup(project, sourceSets, "x86_64Main", "src/targets/x86_64/x86_64Main", nativeMain, X86_64_SOURCE_SETS);
        wireArchGroup(project, sourceSets, "wasm32Main", "src/targets/wasm32/wasm32Main", commonMain, WASM32_SOURCE_SETS);
    }

    private static void wireArchGroup(
        Project project,
        NamedDomainObjectContainer<Object> sourceSets,
        String groupName,
        String relDir,
        Object parentSourceSet,
        List<String> leafNames
    ) {
        if (!project.file(relDir + "/kotlin").isDirectory() || parentSourceSet == null) {
            return;
        }
        Object groupSs = sourceSets.maybeCreate(groupName);
        invokeOneArg(groupSs, "dependsOn", parentSourceSet);
        setSingleKotlinSrcDir(groupSs, relDir + "/kotlin");
        for (String leaf : leafNames) {
            Object leafSs = sourceSets.findByName(leaf);
            if (leafSs != null) {
                invokeOneArg(leafSs, "dependsOn", groupSs);
            }
        }
    }

    private static void excludeFfiActualsFromMainSourceSets(
        NamedDomainObjectContainer<Object> sourceSets,
        List<FeatureSpec> specs
    ) {
        List<String> allPatterns = new ArrayList<>();
        for (FeatureSpec spec : specs) {
            allPatterns.addAll(spec.ffiActualPatterns());
        }
        if (allPatterns.isEmpty()) {
            return;
        }
        for (String ssName : FFI_ACTUAL_EXCLUDE_SOURCE_SETS) {
            Object ss = sourceSets.findByName(ssName);
            if (ss != null) {
                SourceDirectorySet kotlinDirs = (SourceDirectorySet) invokeNoArg(ss, "getKotlin");
                kotlinDirs.exclude(allPatterns);
            }
        }
    }

    private static Object createFeatureMainSourceSet(
        NamedDomainObjectContainer<Object> sourceSets,
        FeatureSpec spec,
        VersionCatalog libs,
        List<Provider<ExternalModuleDependencyBundle>> commonBundles
    ) {
        Object ss = sourceSets.maybeCreate(spec.camelName() + "Main");
        setSingleKotlinSrcDir(ss, spec.mainRelPath() + "/kotlin");
        configureFeatureDependencies(ss, spec.bundleName(), libs, commonBundles, false);
        return ss;
    }

    private static Object createFeatureTestSourceSet(
        NamedDomainObjectContainer<Object> sourceSets,
        FeatureSpec spec,
        VersionCatalog libs,
        List<Provider<ExternalModuleDependencyBundle>> commonBundles
    ) {
        Object ss = sourceSets.maybeCreate(spec.camelName() + "Test");
        setSingleKotlinSrcDir(ss, spec.testRelPath() + "/kotlin");
        configureFeatureDependencies(ss, spec.bundleName(), libs, commonBundles, true);
        return ss;
    }

    private static Object createFfiActualSourceSet(
        NamedDomainObjectContainer<Object> sourceSets,
        String ssName,
        Object parentSs,
        String isolatedRelDir
    ) {
        Object ss = sourceSets.maybeCreate(ssName);
        invokeOneArg(ss, "dependsOn", parentSs);
        setSingleKotlinSrcDir(ss, isolatedRelDir + "/kotlin");
        return ss;
    }

    private static void attachFeatureSourceParents(
        Named target,
        Object compDefaultSs,
        Object featureMain,
        Object featureNativeMain,
        Object featureJvmMain,
        Object featureJsMain
    ) {
        String targetName = target.getName();
        if (featureNativeMain != null && isNativeTarget(target)) {
            invokeOneArg(compDefaultSs, "dependsOn", featureNativeMain);
        } else if (featureJvmMain != null && "jvm".equals(targetName)) {
            invokeOneArg(compDefaultSs, "dependsOn", featureJvmMain);
        } else if (featureJsMain != null && "js".equals(targetName)) {
            invokeOneArg(compDefaultSs, "dependsOn", featureJsMain);
        } else {
            invokeOneArg(compDefaultSs, "dependsOn", featureMain);
        }
    }

    private static void attachFeatureCinterops(
        Project project,
        Object mainComp,
        Object targetSourceSet
    ) {
        @SuppressWarnings("unchecked")
        NamedDomainObjectContainer<Object> cinterops =
            (NamedDomainObjectContainer<Object>) invokeNoArg(mainComp, "getCinterops");
        cinterops.all(cinterop -> {
            String taskName = (String) invokeNoArg(cinterop, "getInteropProcessingTaskName");
            TaskProvider<?> cinteropTask = project.getTasks().named(taskName);
            ConfigurableFileCollection klibFiles = project.files(cinteropTask.map(t -> t.getOutputs().getFiles()));
            klibFiles.builtBy(cinteropTask);
            invokeActionMethod(targetSourceSet, "dependencies", handler -> invokeOneArg(handler, "implementation", klibFiles));
        });
    }

    private static Object createFeatureCompilation(
        Named target,
        FeatureSpec spec,
        Object mainComp,
        Map<String, Object> existingTargetComps
    ) {
        NamedDomainObjectContainer<Object> compilations = compilationContainer(target);
        Object featureComp = compilations.create("feature" + spec.capName());
        invokeOneArg(featureComp, "associateWith", mainComp);
        for (String depFeature : spec.dependsOnFeatures()) {
            Object depComp = existingTargetComps.get(depFeature);
            if (depComp != null) {
                invokeOneArg(featureComp, "associateWith", depComp);
            }
        }
        return featureComp;
    }

    private static Object createFeatureTestCompilation(
        Named target,
        FeatureSpec spec,
        Object mainComp,
        Object featureComp,
        Map<String, Object> existingTargetComps
    ) {
        NamedDomainObjectContainer<Object> compilations = compilationContainer(target);
        Object testComp = compilations.create("feature" + spec.capName() + "Test");
        invokeOneArg(testComp, "associateWith", mainComp);
        invokeOneArg(testComp, "associateWith", featureComp);
        for (String depFeature : spec.dependsOnFeatures()) {
            Object depComp = existingTargetComps.get(depFeature);
            if (depComp != null) {
                invokeOneArg(testComp, "associateWith", depComp);
            }
        }
        return testComp;
    }

    private static void exposeCapabilityVariant(
        Project project,
        Named target,
        FeatureSpec spec,
        Object featureComp
    ) {
        String targetName = target.getName();
        String apiElementsName = (String) invokeNoArg(target, "getApiElementsConfigurationName");
        Configuration srcApiElements = project.getConfigurations().findByName(apiElementsName);
        String publishName = prop(project, "project.name", project.getName());
        String configName = targetName + "Feature" + spec.capName() + "ApiElements";

        Object outgoingArtifact;
        if ("jvm".equals(targetName)) {
            Object output = invokeNoArg(featureComp, "getOutput");
            Object classesDirs = invokeNoArg(output, "getClassesDirs");
            outgoingArtifact = project.getTasks().register(
                targetName + "Feature" + spec.capName() + "Jar",
                Jar.class,
                jar -> {
                    jar.setGroup("build");
                    jar.getArchiveClassifier().set(targetName + "-feature-" + spec.name());
                    jar.from(classesDirs);
                }
            );
        } else {
            outgoingArtifact = invokeNoArg(featureComp, "getCompileTaskProvider");
        }

        project.getConfigurations().create(configName, cfg -> {
            cfg.setCanBeConsumed(true);
            cfg.setCanBeResolved(false);
            cfg.getOutgoing().capability(project.getGroup() + ":" + publishName + "-" + spec.name() + ":" + project.getVersion());
            if (srcApiElements != null) {
                copyTargetAttributes(srcApiElements.getAttributes(), cfg.getAttributes());
            }
            cfg.getOutgoing().artifact(outgoingArtifact);
        });
    }

    @SuppressWarnings("unchecked")
    private static void copyTargetAttributes(AttributeContainer src, AttributeContainer dst) {
        for (Attribute<?> attr : src.keySet()) {
            Object val = src.getAttribute(attr);
            if (val != null) {
                dst.attribute((Attribute<Object>) attr, val);
            }
        }
    }

    private static Object registerFeatureTestTask(
        Project project,
        Named target,
        FeatureSpec spec,
        Object testComp
    ) {
        String targetName = target.getName();
        String runName = "feature" + spec.capName();
        if ("jvm".equals(targetName)) {
            String taskName = targetName + "Feature" + spec.capName() + "Test";
            Object output = invokeNoArg(testComp, "getOutput");
            FileCollection testClassesDirs = (FileCollection) invokeNoArg(output, "getClassesDirs");
            FileCollection allOutputs = (FileCollection) invokeNoArg(output, "getAllOutputs");
            FileCollection runtimeDeps = (FileCollection) invokeNoArg(testComp, "getRuntimeDependencyFiles");
            return project.getTasks().register(taskName, Test.class, test -> {
                test.setGroup("verification");
                test.setDescription("Runs JVM tests for feature '" + spec.name() + "'.");
                test.setTestClassesDirs(testClassesDirs);
                test.setClasspath(project.files(allOutputs, runtimeDeps));
                test.getFilter().setFailOnNoMatchingTests(false);
                if (project.getTasks().getNames().contains("buildAllTargets")) {
                    test.mustRunAfter("buildAllTargets");
                }
            });
        }
        if ("js".equals(targetName)) {
            @SuppressWarnings("unchecked")
            NamedDomainObjectContainer<Object> testRuns =
                (NamedDomainObjectContainer<Object>) invokeNoArg(target, "getTestRuns");
            Object testRun = testRuns.create(runName, run -> invokeOneArg(run, "setExecutionSourceFrom", testComp));
            Object aggTask = invokeNoArg(testRun, "getExecutionTask");
            wireJsYarnLockDependency(project, aggTask);
            invokeActionMethod(testRun, "configureAllExecutions", execRun -> {
                wireJsYarnLockDependency(project, invokeNoArg(execRun, "getExecutionTask"));
            });
            return aggTask;
        }
        if (isNativeTarget(target) && isNativeTargetWithTests(target)) {
            Object binaries = invokeNoArg(target, "getBinaries");
            Object debugType = invokeNoArg(binaries, "getDEBUG");
            Action<Object> configureBinary = testExec -> invokeOneArg(testExec, "setCompilation", testComp);
            invokeTestBinaryCreation(binaries, runName, Collections.singletonList(debugType), configureBinary);
            Object testBinary = findNativeTestBinary(binaries, runName, debugType);
            @SuppressWarnings("unchecked")
            NamedDomainObjectContainer<Object> testRuns =
                (NamedDomainObjectContainer<Object>) invokeNoArg(target, "getTestRuns");
            Object testRun = testRuns.create(runName, run -> invokeOneArg(run, "setExecutionSourceFrom", testBinary));
            return isHostRunnableNativeTarget(targetName) ? invokeNoArg(testRun, "getExecutionTask") : null;
        }
        return null;
    }

    private static void wireJsYarnLockDependency(Project project, Object taskProviderObj) {
        TaskCollection<Task> yarnLock = project.getRootProject().getTasks().matching(
            t -> "kotlinUpgradeYarnLock".equals(t.getName())
        );
        if (taskProviderObj instanceof TaskProvider<?> provider) {
            provider.configure(task -> task.dependsOn(yarnLock));
        }
    }

    private static void wireJsResourceYarnLockTasks(Project project, FeatureSpec spec) {
        String runCap = "Feature" + spec.capName();
        String mainResTask = "js" + runCap + "ProcessResources";
        String testResTask = "js" + runCap + "TestProcessResources";
        TaskCollection<Task> yarnLock = project.getRootProject().getTasks().matching(
            t -> "kotlinUpgradeYarnLock".equals(t.getName())
        );
        project.getTasks().matching(t -> mainResTask.equals(t.getName()) || testResTask.equals(t.getName()))
            .configureEach(task -> task.dependsOn(yarnLock));
    }

    private static void invokeTestBinaryCreation(
        Object binaries,
        String prefix,
        Collection<?> buildTypes,
        Action<?> action
    ) {
        for (Method m : binaries.getClass().getMethods()) {
            if ("test".equals(m.getName()) && m.getParameterCount() == 3) {
                Class<?>[] params = m.getParameterTypes();
                if (params[0] == String.class
                    && Collection.class.isAssignableFrom(params[1])
                    && Action.class.isAssignableFrom(params[2])) {
                    try {
                        m.invoke(binaries, prefix, buildTypes, action);
                        return;
                    } catch (ReflectiveOperationException e) {
                        throw new GradleException("Failed creating native test binary '" + prefix + "'", e);
                    }
                }
            }
        }
        throw new GradleException("KotlinNativeBinaryContainer.test(String, Collection, Action) not found");
    }

    private static Object findNativeTestBinary(Object binaries, String prefix, Object buildType) {
        for (Method m : binaries.getClass().getMethods()) {
            if ("getTest".equals(m.getName()) && m.getParameterCount() == 2) {
                Class<?>[] params = m.getParameterTypes();
                if (params[0] == String.class && params[1].isInstance(buildType)) {
                    try {
                        return m.invoke(binaries, prefix, buildType);
                    } catch (ReflectiveOperationException e) {
                        throw new GradleException("Failed retrieving native test binary '" + prefix + "'", e);
                    }
                }
            }
        }
        throw new GradleException("KotlinNativeBinaryContainer.getTest(String, NativeBuildType) not found");
    }

    private static boolean isHostRunnableNativeTarget(String targetName) {
        String osName = System.getProperty("os.name", "").toLowerCase(Locale.ROOT);
        String arch = System.getProperty("os.arch", "").toLowerCase(Locale.ROOT);
        boolean isArm64 = arch.contains("aarch64") || arch.contains("arm64");
        if (osName.contains("mac")) {
            return isArm64 && "macosArm64".equals(targetName);
        }
        if (osName.contains("linux")) {
            return (isArm64 && "linuxArm64".equals(targetName)) || (!isArm64 && "linuxX64".equals(targetName));
        }
        if (osName.contains("win")) {
            return "mingwX64".equals(targetName);
        }
        return false;
    }

    private static void configureFeatureDependencies(
        Object sourceSet,
        String bundleName,
        VersionCatalog libs,
        List<Provider<ExternalModuleDependencyBundle>> commonBundles,
        boolean isTest
    ) {
        Action<Object> depAction = handler -> {
            if (isTest) {
                Object kotlinTestDep = invokeOneArg(handler, "kotlin", "test");
                invokeOneArg(handler, "implementation", kotlinTestDep);
            }
            for (Provider<ExternalModuleDependencyBundle> commonBundle : commonBundles) {
                invokeOneArg(handler, "implementation", commonBundle);
            }
            if (bundleName != null && !bundleName.isEmpty() && libs != null) {
                Optional<Provider<ExternalModuleDependencyBundle>> featBundle = libs.findBundle(bundleName);
                if (featBundle.isEmpty()) {
                    throw new GradleException("Missing libs bundle '" + bundleName + "' in libs.versions.toml");
                }
                invokeOneArg(handler, "implementation", featBundle.get());
            }
        };
        invokeActionMethod(sourceSet, "dependencies", depAction);
    }

    private static VersionCatalog resolveVersionCatalog(Project project) {
        VersionCatalogsExtension catalogs = project.getExtensions().findByType(VersionCatalogsExtension.class);
        return catalogs != null ? catalogs.find("libs").orElse(null) : null;
    }

    private static List<Provider<ExternalModuleDependencyBundle>> resolveCommonBundles(
        Project project,
        VersionCatalog libs,
        List<String> propKeys
    ) {
        List<Provider<ExternalModuleDependencyBundle>> result = new ArrayList<>();
        if (libs == null) {
            return result;
        }
        for (String propKey : propKeys) {
            String bundleName = prop(project, propKey, "");
            if (!bundleName.isEmpty()) {
                libs.findBundle(bundleName).ifPresent(result::add);
            }
        }
        return result;
    }

    private static List<FeatureSpec> readFeatureSpecs(Project project) {
        Set<String> names = new LinkedHashSet<>();
        for (String name : splitCsv(prop(project, "project.features", ""))) {
            if (!"benchmark".equals(name)) {
                names.add(name);
            }
        }
        for (String key : project.getProviders().gradlePropertiesPrefixedBy("project.feature.").getOrElse(Collections.emptyMap()).keySet()) {
            String rest = key.substring("project.feature.".length());
            int dot = rest.indexOf('.');
            if (dot > 0) {
                names.add(rest.substring(0, dot));
            }
        }

        List<FeatureSpec> specs = new ArrayList<>();
        for (String rawName : names) {
            String name = rawName.trim();
            if (name.isEmpty()) {
                continue;
            }
            String camel = slugToCamelCase(name);
            String cap = camel.substring(0, 1).toUpperCase(Locale.ROOT) + camel.substring(1);
            String prefix = "project.feature." + name + ".";
            String baseDir = trimSlashes(prop(project, prefix + "dir", "src/features/" + name));
            String mainRel = trimSlashes(prop(project, prefix + "mainDir", baseDir + "/" + camel + "Main"));
            String testRel = trimSlashes(prop(project, prefix + "testDir", baseDir + "/" + camel + "Test"));
            Set<String> eligibleTargets = expandTargets(splitCsv(prop(project, prefix + "targets", "")));
            String bundleName = prop(project, prefix + "bundle", "");
            List<String> deps = splitCsv(prop(project, prefix + "dependsOn", ""));
            List<String> ffiActuals = splitCsv(prop(project, prefix + "ffiActuals", ""));
            specs.add(new FeatureSpec(name, camel, cap, baseDir, mainRel, testRel, eligibleTargets, bundleName, deps, ffiActuals));
        }
        return specs;
    }

    private static Set<String> expandTargets(List<String> raw) {
        Set<String> out = new LinkedHashSet<>();
        for (String token : raw) {
            if ("apple".equals(token)) {
                out.addAll(APPLE_TARGETS);
            } else if ("native".equals(token)) {
                out.addAll(APPLE_TARGETS);
                out.addAll(NON_APPLE_NATIVE_TARGETS);
            } else {
                out.add(token);
            }
        }
        return out;
    }

    private static List<String> splitCsv(String raw) {
        if (raw == null || raw.isBlank()) {
            return Collections.emptyList();
        }
        List<String> result = new ArrayList<>();
        for (String part : raw.split(",")) {
            String trimmed = part.trim();
            if (!trimmed.isEmpty()) {
                result.add(trimmed);
            }
        }
        return result;
    }

    private static String slugToCamelCase(String slug) {
        String[] parts = slug.toLowerCase(Locale.ROOT).replace('_', '-').split("-");
        StringBuilder sb = new StringBuilder();
        for (String part : parts) {
            if (part.isEmpty()) {
                continue;
            }
            if (sb.length() == 0) {
                sb.append(part);
            } else {
                sb.append(part.substring(0, 1).toUpperCase(Locale.ROOT)).append(part.substring(1));
            }
        }
        return sb.isEmpty() ? slug : sb.toString();
    }

    private static String trimSlashes(String path) {
        String p = path.replace('\\', '/');
        while (p.startsWith("/")) {
            p = p.substring(1);
        }
        while (p.endsWith("/")) {
            p = p.substring(0, p.length() - 1);
        }
        return p;
    }

    private static String prop(Project project, String key, String defaultValue) {
        return project.getProviders().gradleProperty(key).map(String::trim).getOrElse(defaultValue);
    }

    private static boolean hasAnyNativeTarget(Set<String> eligible) {
        for (String targetName : eligible) {
            if (APPLE_TARGETS.contains(targetName) || NON_APPLE_NATIVE_TARGETS.contains(targetName)) {
                return true;
            }
        }
        return false;
    }

    private static boolean anyNativeTarget(NamedDomainObjectCollection<Named> targets, Set<String> eligible) {
        for (Named target : targets) {
            if (eligible.contains(target.getName()) && isNativeTarget(target)) {
                return true;
            }
        }
        return false;
    }

    private static boolean isNativeTarget(Object target) {
        return hasClassInHierarchy(target.getClass(), "org.jetbrains.kotlin.gradle.plugin.mpp.KotlinNativeTarget");
    }

    private static boolean isNativeTargetWithTests(Object target) {
        return hasClassInHierarchy(target.getClass(), "org.jetbrains.kotlin.gradle.plugin.mpp.KotlinNativeTargetWithTests");
    }

    private static boolean hasClassInHierarchy(Class<?> cls, String fqn) {
        for (Class<?> cur = cls; cur != null; cur = cur.getSuperclass()) {
            if (fqn.equals(cur.getName())) {
                return true;
            }
            for (Class<?> iface : cur.getInterfaces()) {
                if (fqn.equals(iface.getName())) {
                    return true;
                }
            }
        }
        return false;
    }

    private static void setSingleKotlinSrcDir(Object sourceSet, String relDir) {
        SourceDirectorySet kotlinDirs = (SourceDirectorySet) invokeNoArg(sourceSet, "getKotlin");
        kotlinDirs.setSrcDirs(Collections.singletonList(relDir));
    }

    @SuppressWarnings("unchecked")
    private static NamedDomainObjectContainer<Object> compilationContainer(Object target) {
        return (NamedDomainObjectContainer<Object>) invokeNoArg(target, "getCompilations");
    }

    private static Object invokeNoArg(Object target, String methodName) {
        try {
            return target.getClass().getMethod(methodName).invoke(target);
        } catch (ReflectiveOperationException e) {
            throw new GradleException("Failed invoking " + target.getClass().getName() + "#" + methodName + "()", e);
        }
    }

    private static Object invokeOneArg(Object target, String methodName, Object arg) {
        for (Method m : target.getClass().getMethods()) {
            if (methodName.equals(m.getName()) && m.getParameterCount() == 1 && m.getParameterTypes()[0].isInstance(arg)) {
                try {
                    return m.invoke(target, arg);
                } catch (ReflectiveOperationException e) {
                    throw new GradleException("Failed invoking " + target.getClass().getName() + "#" + methodName, e);
                }
            }
        }
        throw new GradleException("Method " + methodName + "(" + arg.getClass().getName() + ") not found on " + target.getClass().getName());
    }

    private static void invokeActionMethod(Object target, String methodName, Action<?> action) {
        for (Method m : target.getClass().getMethods()) {
            if (methodName.equals(m.getName()) && m.getParameterCount() == 1 && Action.class.isAssignableFrom(m.getParameterTypes()[0])) {
                try {
                    m.invoke(target, action);
                    return;
                } catch (ReflectiveOperationException e) {
                    throw new GradleException("Failed invoking " + target.getClass().getName() + "#" + methodName + "(Action)", e);
                }
            }
        }
        throw new GradleException("Method " + methodName + "(Action) not found on " + target.getClass().getName());
    }
}
